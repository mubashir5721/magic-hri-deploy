"""
MAGIC-HRI movement recognition — Streamlit app (card-free hosting).

Same model and same preprocessing as the Gradio app in deploy/app.py
(notebook Step 13), only the UI is Streamlit so it can run on
Streamlit Community Cloud (free, no card needed).

Model: CNN-BiLSTM, 232,821 parameters, input (150, 18), 53 classes.
Trained on 10 participants, validation participant 11 (early stopping).
See model_card.json for the exact LOSO estimate.

Input: one RAW MAGIC-HRI trial CSV (Myo armband, 50 Hz, 19 columns:
timestamp + EMG_0..EMG_7, quat_0..quat_3, acc_0..acc_2, gyro_0..gyro_2).
Output: top-5 movements, 5-group prediction, EMG and IMU plots.

Preprocessing (identical to preprocess.py + loso_common.py):
  1. drop exact duplicate rows, interpolate short NaN gaps
  2. physical units: quat / 16384, acc / 2048 (g), gyro / 16 (deg/s)
  3. EMG -> log(1 + clip(x, 0))
  4. quaternion re-normalised to unit length
  5. z-score with the TRAIN-subjects mean/std, clip to +-12
  6. 3 s windows (150 frames, stride 150, last window aligned to trial end)
  7. trial prediction = mean softmax over all windows of the trial

Files expected next to this file (or in deploy/ or models/):
  model.keras, normalization_stats.json, label_map.json, model_card.json
  examples/*.csv  (optional, shown as clickable examples)

Deploy: Streamlit Community Cloud from GitHub — see DEPLOY-STREAMLIT.md.
"""
import glob
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ----------------------------------------------------------------------------- constants
WINDOW, FS, CLIP = 150, 50, 12.0
MIN_ROWS = 30                      # 0.6 s
MAX_FILE_MB = 25
EMG_COLS = [f"EMG_{i}" for i in range(8)]
SENSOR = (EMG_COLS + [f"quat_{i}" for i in range(4)]
          + [f"acc_{i}" for i in range(3)] + [f"gyro_{i}" for i in range(3)])
EXPECTED = ["timestamp"] + SENSOR

HERE = os.path.dirname(os.path.abspath(__file__))


def _find(name):
    """Find an artefact next to this file, in deploy/ or in models/."""
    for base in (HERE, os.path.join(HERE, "deploy"), os.path.join(HERE, "models")):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return os.path.join(HERE, name)


def _find_examples():
    for base in (os.path.join(HERE, "examples"),
                 os.path.join(HERE, "deploy", "examples")):
        files = sorted(glob.glob(os.path.join(base, "*.csv")))
        if files:
            return files
    return []


# ----------------------------------------------------------------------------- load artefacts (once)
@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_artefacts():
    model = tf.keras.models.load_model(_find("model.keras"), compile=False)
    with open(_find("normalization_stats.json")) as f:
        norm = json.load(f)
    with open(_find("label_map.json")) as f:
        label_map = json.load(f)
    card = {}
    p = _find("model_card.json")
    if os.path.exists(p):
        with open(p) as f:
            card = json.load(f)
    # warm-up so the first user request is fast
    model.predict(np.zeros((1, WINDOW, len(SENSOR)), dtype="float32"), verbose=0)
    return model, norm, label_map, card


# ----------------------------------------------------------------------------- preprocessing
def preprocess(df, mean, std):
    """Raw dataframe -> normalised array [T, 18]. Returns (x, warnings)."""
    warnings = []
    if list(df.columns) != EXPECTED:
        raise ValueError(
            "Wrong CSV format. Expected exactly these columns: timestamp, "
            "EMG_0..EMG_7, quat_0..quat_3, acc_0..acc_2, gyro_0..gyro_2.")
    for c in SENSOR:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) < MIN_ROWS:
        raise ValueError(f"File too short (need at least {MIN_ROWS} rows = {MIN_ROWS / FS:.1f} s).")
    if df[SENSOR].isna().to_numpy().mean() > 0.05:
        raise ValueError("Too many missing values (> 5 %).")
    df[SENSOR] = df[SENSOR].interpolate(limit_direction="both")

    x = df[SENSOR].to_numpy(dtype=np.float64)
    x[:, 8:12] /= 16384.0                                   # quaternion scale
    x[:, 12:15] /= 2048.0                                   # acc -> g
    x[:, 15:18] /= 16.0                                     # gyro -> deg/s
    x[:, :8] = np.log1p(np.clip(x[:, :8], 0, None))         # EMG log(1+x)
    qn = np.linalg.norm(x[:, 8:12], axis=1)
    if abs(np.median(qn) - 1.0) > 0.10:
        warnings.append("Quaternion norm is not ~1 after scaling — training discarded "
                        "such trials, so the prediction may be unreliable.")
    if np.all(x[:, :8].std(axis=0) == 0):
        warnings.append("All EMG channels are flat (sensor disconnected?) — "
                        "training discarded such trials.")
    x[:, 8:12] /= np.clip(qn, 1e-8, None)[:, None]          # exact unit quaternion
    return np.clip((x - mean) / std, -CLIP, CLIP), warnings


def make_windows(x):
    """Same windowing as split_dataset.py (stride = 150 = no overlap)."""
    T = len(x)
    if T < WINDOW:
        x = np.concatenate([x, np.repeat(x[-1:], WINDOW - T, axis=0)], axis=0)
        starts = [0]
    else:
        starts = list(range(0, T - WINDOW + 1, WINDOW))
        if starts[-1] + WINDOW < T:
            starts.append(T - WINDOW)
    return np.stack([x[s:s + WINDOW] for s in starts]).astype("float32")


def plot_signals(z):
    t = np.arange(len(z)) / FS
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for i in range(8):
        axes[0].plot(t, z[:, i] + i * 5, lw=0.7)
    axes[0].set_yticks([i * 5 for i in range(8)])
    axes[0].set_yticklabels([f"EMG {i}" for i in range(8)], fontsize=8)
    axes[0].set_title("EMG channels (normalised)")
    for i, nm in zip(range(12, 18), ["acc x", "acc y", "acc z", "gyro x", "gyro y", "gyro z"]):
        axes[1].plot(t, z[:, i], lw=0.8, label=nm)
    axes[1].set_title("Accelerometer / gyroscope (normalised)")
    axes[1].legend(fontsize=7, ncol=3, loc="upper right")
    for a in axes:
        a.set_xlabel("time (s)")
    fig.tight_layout()
    return fig


def pretty(name):
    """'electric_screwdriver__hold' -> 'Electric screwdriver - hold'."""
    if "__" in name:
        tool, move = name.split("__", 1)
        return f"{tool.replace('_', ' ').capitalize()} - {move.replace('_', ' ')}"
    return name.replace("_", " ").capitalize()


# ----------------------------------------------------------------------------- UI
st.set_page_config(page_title="MAGIC-HRI movement recognition", layout="wide")
st.title("MAGIC-HRI: EMG + IMU movement recognition")

try:
    MODEL, NORM, LABEL_MAP, CARD = load_artefacts()
except Exception as e:
    st.error(
        "Model files nahi mileen. `model.keras`, `normalization_stats.json`, "
        "`label_map.json` aur `model_card.json` ko `streamlit_app.py` ke saath "
        "rakhein (Colab se `MAGIC_HRI_Deploy.zip` / `deploy/` folder download karein).")
    st.code(str(e))
    st.stop()

MEAN = np.array(NORM["mean"], dtype=np.float64)
STD = np.array(NORM["std"], dtype=np.float64)
CLASSES = LABEL_MAP["classes"]
GROUP_ID = np.array([c["group_id"] for c in CLASSES])
GROUP_NAME = {g["group_id"]: g["group"] for g in LABEL_MAP["groups"]}
RAW_NAMES = [c["class_name"] for c in CLASSES]
NAMES = [pretty(n) for n in RAW_NAMES]
GROUP_PRETTY = {k: v.replace("_", " ").capitalize() for k, v in GROUP_NAME.items()}
N_CLASSES, N_GROUPS = len(CLASSES), len(GROUP_NAME)

ARCH = {"cnn1d": "1D-CNN", "cnnlstm": "CNN-BiLSTM"}.get(
    CARD.get("architecture"), CARD.get("architecture", "model"))

st.markdown(
    f"Upload **one raw trial CSV** recorded with a Myo armband (50 Hz, 18 channels: "
    f"8 EMG, 4 quaternion, 3 accelerometer, 3 gyroscope) and the **{ARCH}** model "
    f"predicts which of the **{N_CLASSES} movements / gestures** was performed, "
    f"plus the coarse movement group.")

# --- performance note (honest, reviewer 1): deploy model uses NO per-user norm
est = CARD.get("loso_estimate") or {}
if est:
    st.info(
        f"**Expected performance on a new, unseen person** (leave-one-subject-out, "
        f"{est.get('participants', 11)} participants, {est.get('seeds', 3)} seed(s), "
        f"**no per-person normalisation** — the setting this demo actually uses): "
        f"trial accuracy **{est.get('trial_accuracy_mean', 30.1):.1f}%**, macro-F1 "
        f"**{est.get('trial_macro_f1_mean', 25.1):.1f}%** over {N_CLASSES} classes "
        f"(chance = {100 / N_CLASSES:.1f}%), "
        f"{est.get('trial_group5_accuracy_mean', 69.9):.1f}% for the 5 coarse groups. "
        f"The paper's headline 30.0% macro-F1 uses whole-recording (transductive) "
        f"subject-wise normalisation, which needs the new person's complete recording "
        f"and is **not** what this demo does. Treat the output as a research demo, "
        f"**not** as a reliable controller.")

EXAMPLES = _find_examples()
example_df = None
if EXAMPLES:
    choice = st.selectbox(
        "Example trial (optional — select karein, ya apni CSV upload karein)",
        ["— apni CSV upload karein —"] + [os.path.basename(p) for p in EXAMPLES])
    if choice != "— apni CSV upload karein —":
        example_df = pd.read_csv(os.path.join(os.path.dirname(EXAMPLES[0]), choice))

uploaded = st.file_uploader("Raw trial CSV", type=["csv"])
df = None
source_name = ""
if uploaded is not None:
    df = pd.read_csv(uploaded)
    source_name = uploaded.name
elif example_df is not None:
    df = example_df
    source_name = choice

if df is not None:
    if st.button("Predict", type="primary"):
        with st.spinner("Predict kar raha hoon..."):
            try:
                z, warns = preprocess(df.copy(), MEAN, STD)
                windows = make_windows(z)
                prob = MODEL.predict(windows, verbose=0).mean(axis=0)
                top = np.argsort(prob)[::-1][:5]
                gprob = np.bincount(GROUP_ID, weights=prob, minlength=N_GROUPS)
                g = int(gprob.argmax())

                st.success(
                    f"**Predicted movement:** {NAMES[top[0]]} "
                    f"({prob[top[0]] * 100:.1f}% confidence)")
                st.write(
                    f"**Predicted group:** {GROUP_PRETTY[g]} "
                    f"({gprob[g] * 100:.1f}% confidence)")
                st.write(
                    f"**Trial:** {len(z) / FS:.1f} s, {len(z)} rows, "
                    f"{len(windows)} window(s) of 3 s · File: {source_name}")
                for w in warns:
                    st.warning(w)

                st.subheader("Top-5 movements")
                st.bar_chart(
                    pd.DataFrame(
                        {"probability": [float(prob[i]) * 100 for i in top]},
                        index=[NAMES[i] for i in top]))
                st.subheader("Movement group")
                st.bar_chart(
                    pd.DataFrame(
                        {"probability": [float(gprob[k]) * 100 for k in range(N_GROUPS)]},
                        index=[GROUP_PRETTY[k] for k in range(N_GROUPS)]))
                st.subheader("Input signals")
                st.pyplot(plot_signals(z))
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Prediction fail ho gaya: {e}")

st.markdown("---")
st.caption(
    "Mubashir Hussain Satti · Tajamul Shahzad · Yasir Ali — "
    "Faculty of Computing, Riphah International University, Islamabad. "
    "Dataset: MAGIC-HRI-V01 (github.com/ruancarminati/MAGIC-HRI-V01, commit 3da8eb9).")
