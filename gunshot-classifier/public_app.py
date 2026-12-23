"""Public demo: classify sound recorded from the visitor's own browser microphone.

No file upload. Click the microphone, record a few seconds, press stop. The clip is
cut into overlapping 3-second windows (1-second hop). Every window goes through the
same librosa features and trained model as the live app, and the same alert rule
(confidence threshold + consecutive hits) is applied.

Run locally:   streamlit run public_app.py
"""

from __future__ import annotations

import hashlib
import io
from datetime import datetime

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st

from src.config import DEFAULT_MODEL_PATH
from src.predict import predict_audio

MODEL_RATE = 22_050          # sample rate the model was trained at
WINDOW_S = 3.0               # analysis window length
HOP_S = 1.0                  # step between windows
MAX_SECONDS = 30             # analyse at most the first 30 s of a recording
QUIET_RMS, QUIET_PEAK = 0.005, 0.05   # same silence gate as the live app
ALERT_CLASSES = ("gunshot", "explosion")

st.set_page_config(page_title="Acoustic Threat Detection", page_icon="🔊")


@st.cache_resource
def load_bundle(path: str) -> dict[str, object]:
    """Load the trained model once and keep it between reruns."""
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def analyse_clip(data: bytes, _bundle: dict[str, object]) -> tuple[list[dict], float]:
    """Cut the recording into windows and classify each one with the real model."""
    audio, _ = librosa.load(io.BytesIO(data), sr=MODEL_RATE, mono=True, duration=MAX_SECONDS)
    if audio.size == 0:
        raise ValueError("The recording is empty.")
    duration = audio.size / MODEL_RATE
    window, hop = int(WINDOW_S * MODEL_RATE), int(HOP_S * MODEL_RATE)
    if audio.size <= window:
        starts = [0]
    else:
        starts = list(range(0, audio.size - window + 1, hop))
        if starts[-1] != audio.size - window:
            starts.append(audio.size - window)

    rows: list[dict] = []
    for start in starts:
        chunk = audio[start:start + window]
        t0, t1 = start / MODEL_RATE, min(start / MODEL_RATE + WINDOW_S, duration)
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        peak = float(np.max(np.abs(chunk)))
        if rms < QUIET_RMS and peak < QUIET_PEAK:        # near-silence is skipped
            rows.append({"start_s": t0, "window": f"{t0:.0f}-{t1:.0f} s", "class": "silence", "confidence": 0.0})
            continue
        label, confidence, _ = predict_audio(chunk, _bundle, MODEL_RATE)
        rows.append({"start_s": t0, "window": f"{t0:.0f}-{t1:.0f} s", "class": label, "confidence": float(confidence)})
    return rows, duration


def find_alert(rows: list[dict], threshold: float) -> dict | None:
    """Alert if a gunshot/explosion is confident on consecutive windows."""
    needed = 2 if len(rows) >= 2 else 1
    streak = 0
    for row in rows:
        hit = row["class"] in ALERT_CLASSES and row["confidence"] >= threshold
        streak = streak + 1 if hit else 0
        if streak >= needed:
            return row
    return None


st.title("Real-Time AI-Based Acoustic Threat Detection")
st.caption("Record a sound with your microphone. It is analysed straight away. Nothing is uploaded as a file or saved.")
st.warning(
    "Academic prototype only. It is not a certified safety system. Predictions may be wrong, "
    "and a human must confirm every alert. Do not rely on it for emergencies or personal safety."
)

if not DEFAULT_MODEL_PATH.is_file():
    st.error(f"Trained model not found at {DEFAULT_MODEL_PATH.name}. Add it to the models folder.")
    st.stop()

bundle = load_bundle(str(DEFAULT_MODEL_PATH))
threshold = st.slider("Alert confidence threshold", 0.50, 0.95, 0.70, 0.05)
st.caption("Only gunshot and explosion can raise an alert (two confident windows in a row). Vehicle and ambient never alert.")

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.seen = set()

# Recording at 44.1 kHz keeps the full audio bandwidth that most training clips have.
recording = st.audio_input("Click the microphone, record a few seconds, then press stop", sample_rate=44100)

if recording is not None:
    data = recording.getvalue()
    try:
        with st.spinner("Analysing..."):
            rows, duration = analyse_clip(data, bundle)
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not analyse this recording: {error}")
        st.stop()

    alert = find_alert(rows, threshold)
    scored = [r for r in rows if r["class"] != "silence"]
    best = max(scored, key=lambda r: r["confidence"]) if scored else None

    st.subheader("Current classification")
    if best is None:
        st.info("Only near-silence was heard. Try again closer to the sound source.")
    else:
        left, right = st.columns(2)
        left.metric("Predicted category", best["class"])
        right.metric("Confidence", f"{best['confidence']:.1%}")
        st.progress(min(max(best["confidence"], 0.0), 1.0))

    st.subheader("Emergency alert")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if alert is not None:
        st.error(
            f"POSSIBLE {alert['class'].upper()} detected (confidence {alert['confidence']:.0%}) "
            f"at {alert['start_s']:.0f} s into the recording, analysed {now}. A human must confirm."
        )
    else:
        st.success("No high-confidence gunshot or explosion detected.")

    st.subheader("Window by window")
    table = pd.DataFrame(rows)[["window", "class", "confidence"]]
    table["confidence"] = table["confidence"].map(lambda c: f"{c:.1%}")
    st.dataframe(table, use_container_width=True, hide_index=True)

    clip_id = hashlib.md5(data).hexdigest()
    if clip_id not in st.session_state.seen:           # log each recording once
        st.session_state.seen.add(clip_id)
        st.session_state.history.insert(0, {
            "time": now,
            "strongest window": best["class"] if best else "silence",
            "confidence": f"{best['confidence']:.1%}" if best else "-",
            "alert": alert["class"] if alert else "no",
        })

st.subheader("Detection history (this session)")
if st.session_state.history:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
else:
    st.write("No recordings analysed yet.")

with st.expander("How this works"):
    st.write(
        "Your browser records the clip, which is cut into 3-second windows every second. "
        "librosa converts each window into 119 features, and a Random Forest trained on "
        "UrbanSound8K, ESC-50 and SESA predicts gunshot, explosion, vehicle or ambient. "
        "Near-silent windows are skipped. An alert needs a confident gunshot or explosion "
        "on two windows in a row."
    )