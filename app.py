"""Demo Streamlit: nhập thông tin hội viên -> dự đoán % mỡ cơ thể và mức kinh nghiệm tập luyện.

Chạy: streamlit run app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config
from src.predictor import LEVEL_DESCRIPTIONS, MemberPredictor, Prediction

st.set_page_config(page_title="Ước tính % mỡ & mức tập", page_icon="🏋️", layout="centered")

# Tên, định dạng số và đơn vị dùng trong các cảnh báo về đầu vào
FIELDS = {
    "age": ("tuổi", ".0f", ""),
    "weight_kg": ("cân nặng", ".1f", " kg"),
    "height_m": ("chiều cao", ".2f", " m"),
    "water_intake_l": ("lượng nước", ".1f", " lít/ngày"),
    "workout_frequency": ("tần suất", ".0f", " buổi/tuần"),
}


def amount(col: str, lo: float, hi: float | None = None) -> str:
    """Viết một giá trị hoặc một khoảng kèm đơn vị, ví dụ '80.3–89.8 kg'."""
    _, fmt, unit = FIELDS[col]
    return (format(lo, fmt) if hi is None or lo == hi else f"{lo:{fmt}}–{hi:{fmt}}") + unit


def input_warnings(member: dict, pred: Prediction) -> list[str]:
    """Cảnh báo khi hội viên không giống dữ liệu huấn luyện: từng giá trị quá miền, hoặc tổ hợp chưa từng có."""
    messages = []
    if pred.clamped:
        details = []
        for col in pred.clamped:
            lo, hi = config.INPUT_RANGES[col]
            used = min(max(member[col], lo), hi)
            details.append(f"{FIELDS[col][0]} {amount(col, member[col])} được tính như {amount(col, used)} "
                           f"(dữ liệu chỉ có {amount(col, lo, hi)})")
        messages.append("**Có giá trị ngoài miền dữ liệu:** " + "; ".join(details) + ".")
    if pred.unsupported:
        who = "nam" if member["gender"] == "Male" else "nữ"
        side = "trên" if member["session_duration_h"] > config.LONG_SESSION_H else "không quá"
        usual = ", ".join(f"{FIELDS[col][0]} {amount(col, lo, hi)}" for col, (lo, hi) in pred.unsupported.items())
        messages.append(
            f"**Tổ hợp này không có trong dữ liệu.** Mọi {who} tập {side} 1,5 giờ mỗi buổi trong dữ liệu đều có {usual}. "
            "Mô hình phải ngoại suy, nên các con số dưới đây chỉ để tham khảo và app không đưa ra khoảng dự đoán.")
    return messages


@st.cache_resource
def load_predictor(models_dir: str | None, stamp: tuple) -> MemberPredictor:
    # `stamp` (thời điểm sửa các file mô hình) làm khóa cache: chạy lại train/extend thì app tự nạp lại
    return MemberPredictor(models_dir)


def models_stamp(models_dir: str | None) -> tuple:
    d = Path(models_dir or config.MODELS_DIR)
    return tuple((p.name, p.stat().st_mtime) for p in sorted(d.glob("*.joblib")))


st.title("🏋️ Ước tính % mỡ cơ thể và xếp mức tập")
st.caption("Đồ án môn Nhập môn Khoa học dữ liệu (IT4142)")
st.warning(
    "**Lưu ý:** mô hình được huấn luyện trên dữ liệu tổng hợp (973 dòng của bộ Kaggle *Gym Members Exercise* "
    "và 8757 dòng sinh thêm), trong đó mức kinh nghiệm gần như được sinh theo luật. "
    "Đây là sản phẩm demo cho môn học, **không phải tư vấn y tế hay đánh giá sức khỏe thực tế**."
)

try:
    models_dir = os.environ.get("GYM_MODELS_DIR")
    predictor = load_predictor(models_dir, models_stamp(models_dir))
except FileNotFoundError:
    st.error("Chưa có mô hình đã huấn luyện trong thư mục `models/`. "
             "Hãy chạy lệnh sau ở thư mục gốc dự án rồi tải lại trang:")
    st.code("python -m src.train", language="bash")
    st.stop()

R = config.INPUT_RANGES
st.info("Mô hình chỉ đáng tin với hội viên giống dữ liệu đã học. App sẽ báo nếu có giá trị, hoặc tổ hợp giá trị, "
        "nằm ngoài dữ liệu huấn luyện.")

with st.form("member"):
    st.subheader("Thông tin hội viên")
    c1, c2 = st.columns(2)
    with c1:
        # Không đặt giới hạn trên cho ô số: Streamlit sẽ từ chối giá trị quá lớn và lặng lẽ giữ số cũ.
        # Thay vào đó MemberPredictor kẹp giá trị về biên và app báo cho người dùng.
        age = st.number_input("Tuổi", min_value=0, value=30, step=1)
        gender_vi = st.selectbox("Giới tính", ["Nam", "Nữ"])
        weight = st.number_input("Cân nặng (kg)", min_value=0.0, value=70.0, step=0.5)
        height = st.number_input("Chiều cao (m)", min_value=0.0, value=1.70, step=0.01)
        workout_type = st.selectbox("Loại hình tập chính", config.WORKOUT_TYPES)
        water = st.number_input("Lượng nước uống mỗi ngày (lít)", min_value=0.0, value=2.5, step=0.1)
    with c2:
        frequency = st.slider("Tần suất tập (buổi/tuần)", *R["workout_frequency"], value=3)
        duration = st.slider("Thời lượng mỗi buổi (giờ)", *R["session_duration_h"], value=1.25, step=0.05)
        avg_bpm = st.slider("Nhịp tim trung bình khi tập (bpm)", *R["avg_bpm"], value=145)
        max_bpm = st.slider("Nhịp tim tối đa khi tập (bpm)", *R["max_bpm"], value=180)
        resting_bpm = st.slider("Nhịp tim lúc nghỉ (bpm)", *R["resting_bpm"], value=62)
    st.form_submit_button("Dự đoán", type="primary")

if avg_bpm > max_bpm:
    st.error(f"Nhịp tim trung bình ({avg_bpm} bpm) không thể cao hơn nhịp tim tối đa ({max_bpm} bpm). "
             "Hãy sửa lại rồi bấm **Dự đoán**.")
    st.stop()

member = {
    "age": age, "gender": "Male" if gender_vi == "Nam" else "Female",
    "weight_kg": weight, "height_m": height, "max_bpm": max_bpm, "avg_bpm": avg_bpm,
    "resting_bpm": resting_bpm, "session_duration_h": duration, "water_intake_l": water,
    "workout_frequency": frequency, "workout_type": workout_type,
}
pred = predictor.predict(member)

st.subheader("Kết quả dự đoán")
for message in input_warnings(member, pred):
    st.warning(message)
m1, m2, m3 = st.columns(3)
if pred.unsupported:
    m1.metric("% mỡ cơ thể", f"{pred.fat_percentage:.1f} %", help="Ngoại suy: không có hội viên tương tự trong dữ liệu")
    m1.caption("Không có khoảng dự đoán")
elif pred.fat_lo is not None:
    m1.metric("% mỡ cơ thể", f"{pred.fat_percentage:.1f} %",
              help="Khoảng dự đoán 90 % (conformal): khoảng chứa % mỡ thật của khoảng 90 % hội viên tương tự")
    m1.caption(f"Khoảng dự đoán 90 %: {pred.fat_lo:.1f}–{pred.fat_hi:.1f} %")
else:
    m1.metric("% mỡ cơ thể", f"{pred.fat_percentage:.1f} %", help="Sai số tuyệt đối trung bình trên tập test")
    m1.caption(f"± {pred.fat_mae:.1f} điểm % (MAE tập test)")
m2.metric("Mức kinh nghiệm", f"Mức {pred.experience_level}")
m2.caption(f"Xác suất {pred.probabilities[pred.experience_level]:.0%}")
m3.metric("BMI (tự tính)", f"{pred.bmi:.1f}")

if pred.fat_out_of_range:
    lo, hi = config.FAT_RANGE
    st.caption(f"⚠️ Giá trị dự đoán nằm ngoài miền {lo:.0f}–{hi:.0f} % của dữ liệu huấn luyện; "
               "hãy xem nó như một ước lượng thô.")

st.markdown(f"**Mức {pred.experience_level}:** {LEVEL_DESCRIPTIONS[pred.experience_level]}")
proba = pd.DataFrame({"Mức": [f"Mức {k}" for k in pred.probabilities],
                      "Xác suất": list(pred.probabilities.values())}).set_index("Mức")
st.bar_chart(proba, horizontal=True)

segment = predictor.predict_segment(member)
if segment is not None:
    st.subheader("Phân khúc hội viên")
    sp = segment["profile"]
    st.markdown(
        f"Hội viên này thuộc phân khúc **{segment['name']}** ({sp['share']:.0%} hội viên). "
        f"Trung bình phân khúc: {sp['workout_frequency']:.1f} buổi/tuần × {sp['session_duration_h']:.2f} giờ, "
        f"BMI {sp['bmi']:.1f}, nước {sp['water_intake_l']:.1f} lít/ngày, % mỡ {sp['fat_percentage_mean']:.1f} %."
    )
    with st.expander("Hồ sơ các phân khúc (KMeans, xem report.md mục 4.6)"):
        prof = predictor.segment_profiles
        table = pd.DataFrame({
            "Phân khúc": prof["name"],
            "Tỉ lệ": prof["share"].map("{:.0%}".format),
            "Tuổi TB": prof["age"].round(1),
            "BMI TB": prof["bmi"].round(1),
            "Buổi/tuần": prof["workout_frequency"].round(2),
            "Giờ/buổi": prof["session_duration_h"].round(2),
            "Nước (lít)": prof["water_intake_l"].round(2),
            "% mỡ TB": prof["fat_percentage_mean"].round(1),
            "% mức 3": prof["level_3_share"].map("{:.0%}".format),
            "% nữ": prof["female_share"].map("{:.0%}".format),
        }).set_index("Phân khúc")
        st.dataframe(table)
        st.caption("Silhouette thấp (≈ 0,16): đây là cách chia hữu ích để mô tả, không phải các 'kiểu hội viên' "
                   "tách biệt rõ trong dữ liệu.")

if predictor.interval_method is None or segment is None:
    st.info("Chưa có đủ các phân tích mở rộng (khoảng dự đoán, phân khúc, …). "
            "Chạy `python -m src.extend` rồi tải lại trang.")

with st.expander("Về mô hình"):
    names = predictor.model_names
    notes = [
        f"Mô hình % mỡ: **{names['fat']}** (chọn theo MAE 5-fold CV), MAE tập test {pred.fat_mae:.2f} điểm %.",
        f"Mô hình mức kinh nghiệm: **{names['exp']}** (chọn theo macro-F1 5-fold CV).",
        "Cả hai dùng cùng một bộ đầu vào; lượng calo không được hỏi vì hội viên không biết trước "
        "và nó gần như được suy ra từ thời lượng × nhịp tim.",
    ]
    if predictor.interval_method:
        method = "CQR (GradientBoosting quantile)" if predictor.interval_method == "cqr" else "split conformal"
        notes.append(f"Khoảng dự đoán 90 %: **{method}**, hiệu chỉnh trên một phần tập train; độ phủ thực nghiệm "
                     "trên tập test xem `report.md` mục 4.5. Đây là khoảng dự đoán cho một hội viên, "
                     "không phải khoảng tin cậy của giá trị trung bình.")
    notes.append("Mã nguồn và báo cáo đầy đủ: xem `README.md` và `report.md`.")
    st.markdown("\n".join(f"- {n}" for n in notes))

with st.expander("Phân tích thêm cho hội viên này (what-if & đối chiếu luật đơn giản)"):
    from src.baselines import LevelRuleClassifier
    from src.preprocessor import Preprocessor

    clamped_member, _ = predictor.clamp(member)
    durations = [round(0.5 + 0.05 * i, 2) for i in range(31)]
    sweep_df = pd.DataFrame([{**clamped_member, "session_duration_h": d} for d in durations])
    sweep_X = Preprocessor().transform_inputs(sweep_df)
    sweep_fat = predictor.fat_bundle["pipeline"].predict(sweep_X)

    st.markdown(
        "**Ảnh hưởng của thời lượng buổi tập (giữ nguyên các thông số khác):** "
        "trong dữ liệu này, ngưỡng **1,5 giờ** tách hai dải % mỡ rõ rệt."
    )
    chart_df = pd.DataFrame({"Thời lượng (giờ)": durations, "% mỡ dự đoán (%)": sweep_fat}).set_index(
        "Thời lượng (giờ)"
    )
    st.line_chart(chart_df)

    rule_level = int(LevelRuleClassifier().predict(pd.DataFrame([clamped_member]))[0])
    match_text = "trùng" if rule_level == pred.experience_level else "khác"
    st.markdown(
        f"**Đối chiếu luật if-else (xếp mức):** luật 4 dòng cho **Mức {rule_level}** "
        f"({match_text} với mô hình chính: Mức {pred.experience_level})."
    )
    if clamped_member["resting_bpm"] >= clamped_member["avg_bpm"]:
        st.markdown(
            f"**Lưu ý nhịp tim:** nhịp tim nghỉ ({clamped_member['resting_bpm']} bpm) "
            f"≥ nhịp tim trung bình khi tập ({clamped_member['avg_bpm']} bpm)."
        )

