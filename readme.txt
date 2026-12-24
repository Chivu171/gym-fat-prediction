HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHƯƠNG TRÌNH
Đề tài: Ước tính % mỡ cơ thể và xếp mức tập cho hội viên phòng gym
Môn học: Nhập môn Khoa học dữ liệu (IT4142)
Nhóm 3:  Vũ Đình Tuấn Nghĩa (20236048), Trần Chí Vũ (20236060),
         Nguyễn Hoàng Tín (20236055), Nguyễn Kim Sơn (20236052)
Giảng viên hướng dẫn: Đàm Quang Tuấn
======================================================================

Mọi lệnh dưới đây đều chạy tại THƯ MỤC GỐC của dự án (thư mục chứa file app.py).
Ví dụ lệnh viết cho macOS/Linux. Trên Windows, khác biệt được ghi chú [Windows].

CHỈ MUỐN XEM ỨNG DỤNG: nếu thư mục models/ đã có sẵn 4 file .joblib thì làm Bước 1, 2, 3
rồi chuyển thẳng tới Bước 6, không cần huấn luyện lại.


BƯỚC 1. CHUẨN BỊ
----------------
- Cài Python 3.12 (https://www.python.org/downloads/). Python 3.13 và 3.14 cũng dùng được và
  cho cùng kết quả. Python 3.11 trở xuống không cài được các thư viện này.
  Kiểm tra bằng lệnh:
      python3.12 --version
  [Windows] dùng:  py -3.12 --version
            chưa có thì cài nhanh trong PowerShell:  winget install -e --id Python.Python.3.12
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

Các phiên bản đã được ghim cố định (==). Dùng đúng các phiên bản này thì chạy lại sẽ ra đúng
các con số trong báo cáo, trên cả Windows, macOS và Linux.


BƯỚC 4. HUẤN LUYỆN MÔ HÌNH
-------------------------
      python -m src.train

- Thời gian tùy máy: khoảng 2 phút trên laptop 10 nhân, khoảng 10 phút trên máy 2 nhân.
- Script sẽ:
  + đọc và kiểm tra dữ liệu, rồi chia train/test theo tỉ lệ 80/20;
  + tinh chỉnh 6 mô hình hồi quy và 5 mô hình phân loại bằng 5-fold CV;
  + lưu mô hình tốt nhất vào models/fat_best.joblib và models/exp_best.joblib;
  + ghi bảng kết quả vào reports/results/ và hình vẽ vào reports/figures/.
- Các tùy chọn:
      python -m src.train --task fat        chỉ chạy bài toán % mỡ (giữ kết quả của bài toán kia)
      python -m src.train --task exp        chỉ chạy bài toán mức kinh nghiệm
      python -m src.train --fast            chạy nhanh (ít cấu hình hơn)
      python -m src.train --out-dir DIR     ghi kết quả vào DIR thay vì models/ và reports/
      python -m src.train --no-shap         bỏ qua bước SHAP
  Lưu ý: "--fast" không kèm "--out-dir" sẽ GHI ĐÈ kết quả chính bằng kết quả chạy nhanh.
  Muốn khôi phục thì chạy lại "python -m src.train".


BƯỚC 4b. CHẠY CÁC PHÂN TÍCH MỞ RỘNG
----------------------------------
      python -m src.extend

- Cần các mô hình của Bước 4. Lệnh này không huấn luyện lại mô hình chính, mất 1–3 phút.
- Các bước (chạy riêng bằng --only):
      python -m src.extend --only baselines so mô hình với luật đơn giản
      python -m src.extend --only origin    đối chiếu dòng sinh thêm với 973 dòng gốc
      python -m src.extend --only audit     CV theo nhóm láng giềng, đối chứng dương
      python -m src.extend --only intervals khoảng dự đoán 90 % cho % mỡ
      python -m src.extend --only segments  phân khúc hội viên bằng KMeans
- Kết quả ghi vào reports/results/ (baselines.json, origin_check.json, audit_*, fat_intervals*,
  segments_*, extend_summary.json),
  reports/figures/ (audit_*.png, fat_intervals_*.png, segments_*.png)
  và models/ (fat_interval.joblib, segments.joblib — dùng trong app).
- Nếu đã chạy "src.train --sample N --out-dir DIR" thì dùng cùng "--sample N --out-dir DIR".


BƯỚC 4c. ĐỐI CHIẾU SỐ LIỆU VỚI BÁO CÁO
-------------------------------------
      python -m src.verify

- Lệnh này đọc kết quả vừa chạy ở Bước 4 và 4b, dựng lại từng dòng bảng rồi so với report.md
  và README.md. Dòng cuối phải là "tất cả đều khớp". Nếu có chỗ lệch, chương trình in ra cả
  giá trị trong báo cáo lẫn giá trị vừa tính.
- Nếu có cảnh báo về phiên bản thư viện, hãy chạy lại "pip install -r requirements.txt".


BƯỚC 5. CHẠY NOTEBOOK EDA
------------------------
Notebook notebooks/01_eda.ipynb đã được chạy sẵn và lưu output. Để xem hoặc chạy lại:
      jupyter notebook notebooks/01_eda.ipynb
Hoặc chạy toàn bộ notebook không cần giao diện:
      jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
Notebook lưu 9 hình eda_*.png vào reports/figures/.


BƯỚC 6. CHẠY ỨNG DỤNG DEMO (STREAMLIT)
-------------------------------------
Thư mục models/ phải có mô hình (nộp kèm sẵn, hoặc tạo ở Bước 4 và 4b). Chạy:
      streamlit run app.py
Trình duyệt sẽ mở http://localhost:8501. Nếu không tự mở, hãy dán địa chỉ này vào trình duyệt.
Cách dùng:
  1. Nhập thông tin hội viên: tuổi, giới tính, cân nặng, chiều cao, loại hình tập, lượng nước,
     tần suất tập, thời lượng buổi tập và nhịp tim.
  2. Bấm "Dự đoán".
  3. Xem kết quả: % mỡ cơ thể kèm khoảng dự đoán 90 % (nếu đã chạy Bước 4b; nếu chưa thì
     hiển thị ± sai số MAE), mức kinh nghiệm 1–3 kèm xác suất từng mức, BMI
     được tính tự động, và phân khúc hội viên (nếu đã chạy Bước 4b).
  4. Giá trị ngoài miền dữ liệu (ví dụ 200 kg) được kẹp về biên và app báo rõ. Nếu không có
     hội viên nào như vậy trong dữ liệu, app cảnh báo và không hiện khoảng dự đoán.
Ví dụ nên thử: nam, 85 kg, 1,75 m, 3,5 lít nước, 4 buổi/tuần; kéo thời lượng từ 1,0 lên 1,8 giờ
thì % mỡ dự đoán giảm từ 24,9 xuống 12,6 và mức kinh nghiệm tăng từ 2 lên 3.
Muốn dừng ứng dụng thì nhấn Ctrl + C trong terminal.


BƯỚC 7. CHẠY KIỂM THỬ
--------------------
      pytest -q
Kết quả mong đợi: "64 passed" (dưới 2 phút). Bộ kiểm thử gồm:
  - kiểm tra dữ liệu;
  - kiểm tra tiền xử lý;
  - một lần huấn luyện nhanh đầu-cuối trên 1500 dòng, ghi vào thư mục tạm;
  - máy đang dùng có ra đúng các con số của nhóm không, và báo cáo có khớp file kết quả không;
  - kiểm tra MemberPredictor;
  - kiểm tra giao diện Streamlit bằng AppTest;
  - luật đơn giản, đối chiếu dòng gốc, kiểm tra tổ hợp đầu vào lạ;
  - CV theo nhóm láng giềng (cách gom nhóm, đối chứng dương, đầu ra của src.extend --fast);
  - khoảng dự đoán (lượng tử conformal, độ phủ, hiển thị trong app);
  - phân khúc hội viên (chọn k, đặt tên, hiển thị trong app).


BƯỚC 8. XỬ LÝ SỰ CỐ
------------------
- "python3.12: command not found":
  Bạn chưa cài Python 3.12, hoặc nó chưa có trong PATH. Trên macOS có thể dùng: brew install python@3.12
- Lỗi khi "pip install" (ví dụ không build được gói):
  Hãy chắc chắn venv đang dùng Python 3.12 (chạy "python --version"). Python 3.11 trở xuống không cài được.
- [Windows] "No suitable Python runtime found" khi chạy "py -3.12":
  Máy chưa có Python 3.12. Chạy "winget install -e --id Python.Python.3.12" rồi làm lại Bước 2.
  Nếu máy đã có Python 3.13 hoặc 3.14 thì chỉ cần thay số, ví dụ "py -3.13 -m venv .venv".
- [Windows] "The module '.venv' could not be loaded":
  Môi trường ảo chưa được tạo. Hãy làm lại Bước 2 cho tới khi có thư mục .venv.
- [Windows] PowerShell báo "running scripts is disabled on this system" khi chạy activate:
  Dùng Command Prompt (cmd) thay cho PowerShell, hoặc chạy lệnh này trước rồi activate lại:
      Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
- [Windows] pip báo "No such file or directory" với một đường dẫn rất dài:
  Thư mục dự án nằm quá sâu. Hãy chuyển nó ra chỗ ngắn hơn, ví dụ D:\gym-fat-prediction, rồi cài lại.
- Lỗi khi cài gói "turbohtml" trên Mac chip Intel:
  Gói này chỉ dùng cho notebook. Hãy xóa bốn dòng jupyter, nbconvert, nbformat, ipykernel trong
  requirements.txt rồi cài lại; huấn luyện, đối chiếu số liệu và ứng dụng không cần chúng.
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
                      MemberPredictor, OriginChecker, LeakageAuditor, FatIntervalModel,
                      SupportChecker, MemberSegmenter, forest.py, baselines.py, train.py,
                      extend.py, verify.py
  data/               bộ dữ liệu CSV
  notebooks/          notebook EDA
  reports/figures/    hình vẽ
  reports/results/    bảng kết quả (CSV/JSON)
  models/             mô hình đã huấn luyện (4 file .joblib)
  presentation/       slide thuyết trình (slides.html, slides.pdf)
  tests/              kiểm thử pytest
  report.md, .pdf     báo cáo
  README.md           giới thiệu dự án
