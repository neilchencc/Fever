import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import io, base64


# ============================================================
# Settings — 請依訓練時的設定確認
# ============================================================

MODEL_DIR = "."                                  # 模型檔所在資料夾
MODEL_FILE = os.path.join(MODEL_DIR, "zero_final_model.h5")
WEIGHTS_FILE = os.path.join(MODEL_DIR, "zero_final_weights.h5")
LOGO_FILE = "logo.png"

THRESHOLD = 0.5          # 與訓練程式相同：prob > 0.5 判為發燒

# 圖片轉成模型輸入的方式，必須和產生 PNG_zero_train_X.npy 時一致
COLOR_ORDER = "RGB"      # 訓練資料的體溫線是 [0, 0, 255]（藍）→ RGB 順序
SCALE = "0-255"          # "0-255"：PNG_Dataset（原始像素值）
                         # "01int"：PNG_Dataset_01int（X // 255，只剩 0/1）
                         # "0-1"  ：除以 255.0


# ============================================================
# Image helper — 直接把圖片內嵌成 base64，不經過 Streamlit 的 /media 網址
# （部分網路環境或瀏覽器會擋 /media，導致圖片破圖）
# ============================================================

def show_image(img, width=None, caption=None, center=False, pixelated=False):
    buf = io.BytesIO()
    if isinstance(img, Image.Image):
        img.save(buf, format="PNG")
    elif isinstance(img, (bytes, bytearray)):
        buf.write(img)
    else:  # matplotlib figure
        img.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    b64 = base64.b64encode(buf.getvalue()).decode()
    w = f"width:{width}px;max-width:100%;" if width else "width:100%;"
    align = "text-align:center;" if center else ""
    px = "image-rendering:pixelated;" if pixelated else ""
    cap = (f'<div style="font-size:0.85rem;color:#6b7280;margin-top:4px;">{caption}</div>'
           if caption else "")
    st.markdown(
        f'<div style="{align}margin-bottom:8px;">'
        f'<img src="data:image/png;base64,{b64}" style="{w}{px}">'
        f'{cap}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# Page config & Logo
# ============================================================

st.set_page_config(
    page_title="Fever Prediction (DenseNet121)",
    page_icon=LOGO_FILE if os.path.exists(LOGO_FILE) else "🌡️",
    layout="centered",
)

if os.path.exists(LOGO_FILE):
    show_image(Image.open(LOGO_FILE), width=320, center=True)

st.title("📈 Fever Prediction in Children")
st.caption("DenseNet121 · temperature-curve image model (zero substitution)")

st.markdown("""
**App Description:**
This app uses body temperature records from **08:00 of the previous day
to 08:00 of the current day**. The temperatures are converted into a
**224 × 224 temperature-curve image**, and a **DenseNet121** model predicts
whether a fever may occur in the coming day.

**Input Method:**
Enter body temperatures directly in the table below, then press
**"Start Prediction"**.

**Note:**
(1) The interval between any two consecutive temperature measurements
should not exceed 8 hours.

(2) The interval between the first and last temperature measurements
should be at least 19 hours.

**Disclaimer:**
The prediction results provided by this app are for research and informational purposes only.
They should not be considered as medical advice, diagnosis, or a substitute for professional
medical judgment. Clinical decisions should always be made by qualified healthcare professionals
based on comprehensive clinical evaluation.
""")


# ============================================================
# Image generation — 與 PNG.ipynb 的 png_zero() 相同
# ============================================================

def make_png_zero(times, bts, width=224, height=224):
    """
    times: 0–23（自 Day1 08:00 起算的小時數）
    bts  : 體溫 (°C)
    回傳 OpenCV 格式 (BGR) 的 224×224×3 uint8 影像
    白底、灰色格線 (200,200,200)、藍色體溫線，無 38°C 紅線
    （與 PNG_Dataset/PNG_zero_*_X.npy 相同）
    """
    WHITE = (255, 255, 255)
    GRID = (200, 200, 200)   # 訓練資料的格線是灰色
    BLUE = (255, 0, 0)       # BGR

    img = np.full((height, width, 3), WHITE, dtype=np.uint8)

    times = np.asarray(times, dtype=float)
    bts = np.asarray(bts, dtype=float)

    x_norm = np.clip((times / 23.0) * (width - 1), 0, width - 1).astype(np.int32)
    y_norm = np.clip(((43.0 - bts) / 8.0) * (height - 1), 0, height - 1).astype(np.int32)

    # 水平格線（每 0.5°C）
    for bt in np.arange(35.0, 43.1, 0.5):
        y = int(((43.0 - bt) / 8.0) * (height - 1))
        cv2.line(img, (0, y), (width - 1, y), GRID, 1)

    # 垂直格線（每小時）
    for t in range(24):
        x = int((t / 23.0) * (width - 1))
        cv2.line(img, (x, 0), (x, height - 1), GRID, 1)

    # 體溫折線
    for i in range(1, len(x_norm)):
        cv2.line(img,
                 (int(x_norm[i - 1]), int(y_norm[i - 1])),
                 (int(x_norm[i]), int(y_norm[i])),
                 BLUE, 2)
    return img


def to_model_input(img_bgr):
    """把 BGR 圖轉成模型輸入 (1, 224, 224, 3)，須與訓練時一致"""
    img = img_bgr
    if COLOR_ORDER == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if SCALE == "01int":
        x = (img // 255).astype("float32")      # 與 06_00_dataset_01_int 相同
    elif SCALE == "0-1":
        x = img.astype("float32") / 255.0
    else:
        x = img.astype("float32")
    return np.expand_dims(x, axis=0)


# ============================================================
# Model loading — 參考 06_13_PNG_Densenet121 的 build_model()
# ============================================================

def build_model(input_shape=(224, 224, 3), dense_units=(32,), dropout_rate=0.0):
    from tensorflow.keras.applications import DenseNet121
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
    from tensorflow.keras.models import Model

    base = DenseNet121(weights=None, include_top=False, input_shape=input_shape)
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(dropout_rate)(x)
    for u in dense_units:
        x = Dense(u, activation="relu")(x)
        x = Dropout(dropout_rate)(x)
    out = Dense(1, activation="sigmoid")(x)
    return Model(inputs=base.input, outputs=out)


@st.cache_resource(show_spinner="Loading DenseNet121 model…")
def load_cnn_model():
    errors = []

    # 1) 重建與訓練相同的架構，再載入權重（Keras 2 / Keras 3 都可用）
    if os.path.exists(WEIGHTS_FILE):
        try:
            model = build_model()
            model.load_weights(WEIGHTS_FILE)
            return model, "build_model() + zero_final_weights.h5"
        except Exception as e:
            errors.append(f"weights: {e}")

    # 2) 讀完整模型（舊版 Keras 存的 .h5 在 Keras 3 可能無法讀）
    if os.path.exists(MODEL_FILE):
        try:
            from tensorflow.keras.models import load_model
            return load_model(MODEL_FILE, compile=False), "zero_final_model.h5"
        except Exception as e:
            errors.append(f"full model: {e}")

    if not errors:
        raise FileNotFoundError("找不到 zero_final_weights.h5 或 zero_final_model.h5")
    raise RuntimeError(" | ".join(errors))


# ============================================================
# Manual Temperature Entry
# ============================================================

st.subheader("🌡️ Manual Temperature Entry")

all_times = ([("Day1", f"{h:02d}:00") for h in range(8, 24)]
             + [("Day2", f"{h:02d}:00") for h in range(0, 8)])

manual_df = pd.DataFrame(all_times, columns=["Day", "Time"])
manual_df["Temperature"] = np.nan

edited_df = st.data_editor(
    manual_df,
    num_rows="fixed",
    use_container_width=True,
    hide_index=True,
    column_config={
        "Day": st.column_config.TextColumn("Day", disabled=True),
        "Time": st.column_config.TextColumn("Time", disabled=True),
        "Temperature": st.column_config.NumberColumn(
            "Temperature (°C)", min_value=30.0, max_value=45.0, step=0.1, format="%.1f"),
    },
)

st.markdown("---")
start_prediction = st.button("🔮 Start Prediction", type="primary", use_container_width=True)


# ============================================================
# Prediction
# ============================================================

if start_prediction:

    df = edited_df.copy()
    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
    df = df.dropna(subset=["Temperature"]).copy()

    if df.empty:
        st.warning("⚠️ Please enter body temperature data before starting the prediction.")
        st.stop()

    # ---------- Day1 / Day2 → DateTime ----------
    today = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    day1_date, day2_date = today - timedelta(days=1), today
    start_time = today - timedelta(hours=16)     # Day1 08:00
    end_time = today + timedelta(hours=8)        # Day2 08:00

    def create_datetime(row):
        t = datetime.strptime(row["Time"], "%H:%M").time()
        d = day1_date if row["Day"] == "Day1" else day2_date
        return datetime.combine(d.date(), t)

    df["DateTime"] = df.apply(create_datetime, axis=1)
    df = df[(df["DateTime"] >= start_time) & (df["DateTime"] <= end_time)]
    df = df.sort_values("DateTime").reset_index(drop=True)

    if len(df) < 2:
        st.warning("⚠️ At least two temperature measurements are required for prediction.")
        st.stop()

    # ---------- Data quality check ----------
    gaps = df["DateTime"].diff().dropna().dt.total_seconds() / 3600
    if gaps.max() > 8:
        st.warning(f"⚠️ The maximum interval between consecutive measurements is "
                   f"{gaps.max():.1f} hours. It should not exceed 8 hours.")

    span = (df["DateTime"].max() - df["DateTime"].min()).total_seconds() / 3600
    if span < 19:
        st.warning(f"⚠️ The interval between the first and last measurements is only "
                   f"{span:.1f} hours. It should be at least 19 hours.")

    # ---------- Time (0–23, 自 Day1 08:00 起算) ----------
    df["Hour"] = (df["DateTime"] - start_time).dt.total_seconds() / 3600

    # ---------- Generate 224×224×3 image ----------
    img_bgr = make_png_zero(df["Hour"].to_numpy(), df["Temperature"].to_numpy())
    x_input = to_model_input(img_bgr)

    # ---------- Predict ----------
    try:
        model, source = load_cnn_model()
        prob = float(model.predict(x_input, verbose=0).flatten()[0])
        pred = int(prob > THRESHOLD)

        st.subheader("🤖 Prediction Result")
        if pred == 1:
            text, color = "🌡️ Prediction: Fever expected in the coming day", "#b91c1c"
        else:
            text, color = "✅ Prediction: No fever expected in the coming day", "#15803d"

        st.markdown(
            f"""
            <div style="font-size:28px;font-weight:700;color:{color};
                        margin-top:10px;margin-bottom:18px;line-height:1.5;">
                {text}
                <span style="margin-left:25px;font-size:26px;font-weight:700;">
                    Probability: {prob:.1%}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Model: DenseNet121 ({source}) · threshold = {THRESHOLD}")

    except FileNotFoundError as e:
        st.error(f"❌ Missing model file: {e}")
    except Exception as e:
        st.error(f"❌ Error loading or running the DenseNet121 model: {e}")

    # ---------- Show model input image ----------
    st.subheader("🖼️ Model Input Image (224 × 224)")
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    c1, c2 = st.columns([1, 2])
    with c1:
        show_image(Image.fromarray(rgb), width=224, caption="Image fed to the model", pixelated=True)
    with c2:
        show_image(Image.fromarray(rgb).resize((448, 448), Image.NEAREST),
                   width=448, caption="Enlarged view", pixelated=True)

    # ---------- Temperature trend ----------
    st.subheader("📉 Temperature Trend")
    # 與模型輸入圖相同的畫法：白底 (255,255,255)、灰色格線 (200,200,200)、
    # 藍色體溫線 (0,0,255)；格線每小時一條、每 0.5°C 一條，無 38°C 紅線
    WHITE_MPL = (1.0, 1.0, 1.0)
    GRID_MPL = (200 / 255, 200 / 255, 200 / 255)
    BLUE_MPL = (0.0, 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=WHITE_MPL)
    ax.set_facecolor(WHITE_MPL)
    ax.plot(df["DateTime"], df["Temperature"], color=BLUE_MPL, linewidth=2,
            label="Temperature")

    hourly = pd.date_range(start=start_time, end=start_time + timedelta(hours=23), freq="1h")
    labels = [f"{'Day1' if t.date() == day1_date.date() else 'Day2'} {t.strftime('%H:%M')}"
              for t in hourly]
    ax.set_xticks(hourly)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlim(hourly[0], hourly[-1])
    ax.set_yticks(np.arange(35.0, 43.01, 0.5))
    ax.set_ylim(35, 43)
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(True, color=GRID_MPL, linewidth=1, alpha=1.0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID_MPL)
    plt.tight_layout()
    show_image(fig)
    plt.close(fig)

else:
    st.info("⬆️ Please enter the child's temperature data and press "
            "**Start Prediction** to begin the analysis.")


# ============================================================
# Self-check（側邊欄）：用訓練時的 X_test 圖片確認模型載入是否正確
# 需要 selfcheck.npz（由 notebook 產生，含 X 與 notebook 的預測機率 p）
# ============================================================

if os.path.exists("selfcheck.npz"):
    with st.sidebar:
        st.markdown("### 🔧 Self-check")
        if st.button("Run self-check"):
            try:
                d = np.load("selfcheck.npz")
                Xs, ps = d["X"].astype("float32"), d["p"]
                model, source = load_cnn_model()
                pa = model.predict(Xs, verbose=0).flatten()
                diff = np.abs(pa - ps)
                st.write(f"Model: {source}")
                st.dataframe(pd.DataFrame({"notebook": ps.round(4), "app": pa.round(4),
                                           "abs diff": diff.round(4)}), hide_index=True)
                if diff.max() < 0.01:
                    st.success("✅ 模型載入正確（與 notebook 預測一致）")
                else:
                    st.error(f"❌ 最大差異 {diff.max():.3f}：模型權重載入有問題")

                # 比較 app 畫的圖與訓練圖的顏色組成
                x0 = d["X"][0]
                cols, cnt = np.unique(x0.reshape(-1, 3), axis=0, return_counts=True)
                st.write("訓練圖顏色（前 5）：")
                st.write(pd.DataFrame({"color": [str(c.tolist()) for c in cols],
                                       "pixels": cnt}).sort_values("pixels", ascending=False).head(5))
                show_image(Image.fromarray(np.clip(x0 * (255 if x0.max() <= 1 else 1), 0, 255)
                                           .astype("uint8")), width=224,
                           caption="Training image X[0]", pixelated=True)
            except Exception as e:
                st.error(f"Self-check error: {e}")
