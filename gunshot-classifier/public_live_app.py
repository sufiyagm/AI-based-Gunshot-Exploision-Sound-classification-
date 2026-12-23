"""Public live monitor: continuous analysis of the visitor's BROWSER microphone.

Press "Start Monitoring": the browser streams microphone audio to this app (WebRTC).
A rolling 3-second window is classified about once per second by the same librosa
features and trained model as the local live app. No stop is needed to get results.

Run locally:   streamlit run public_live_app.py
Needs:         pip install streamlit-webrtc
"""

from __future__ import annotations

import queue
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from src.config import DEFAULT_MODEL_PATH
from src.predict import predict_audio

WINDOW_S = 3.0                       # analysis window
HOP_S = 1.0                          # analyse about once per second
QUIET_RMS, QUIET_PEAK = 0.005, 0.05  # same silence gate as the local live app
ALERT_CLASSES = ("gunshot", "explosion")
COOLDOWN_S = 10.0

st.set_page_config(page_title="Live Acoustic Threat Monitor", page_icon="🔊")
st.title("Real-Time AI-Based Acoustic Threat Detection")
st.caption("Browser microphone, 3-second rolling windows, about one analysis per second. Audio is analysed in memory and never saved.")
st.warning(
    "Academic prototype only. It is not a certified safety system. Predictions may be wrong, "
    "and a human must confirm every alert. Do not rely on it for emergencies or personal safety."
)

if not DEFAULT_MODEL_PATH.is_file():
    st.error(f"Trained model not found ({DEFAULT_MODEL_PATH.name}). Add it to the models folder.")
    st.stop()


@st.cache_resource
def load_bundle(path: str) -> dict[str, object]:
    return joblib.load(path)


bundle = load_bundle(str(DEFAULT_MODEL_PATH))

# ---------------- session state (survives Streamlit reruns) ----------------
S = st.session_state
S.setdefault("buf", np.zeros(0, dtype=np.float32))   # latest audio at the browser's sample rate
S.setdefault("sr", 48_000)
S.setdefault("fresh", 0)                              # samples received since last analysis
S.setdefault("windows", 0)
S.setdefault("hits", 0)
S.setdefault("last_alert", float("-inf"))
S.setdefault("alerts", [])
S.setdefault("ack", 0)                                # alerts before this index are acknowledged
S.setdefault("label", "-")
S.setdefault("conf", 0.0)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Alert confidence threshold", 0.50, 0.95, 0.70, 0.05)
    confirm = st.slider("Consecutive windows needed", 1, 4, 2)
    st.caption("Only gunshot and explosion can alert. Vehicle and ambient never do. 10 s cooldown after each alert.")


def ice_servers() -> list[dict]:
    """STUN always; add a TURN server if one is configured in Streamlit secrets."""
    servers: list[dict] = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        turn = st.secrets["turn"]
        servers.append({"urls": [turn["url"]], "username": turn["username"], "credential": turn["credential"]})
    except Exception:  # no secrets configured
        pass
    return servers


options = dict(
    key="live-monitor",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=1024,
    rtc_configuration={"iceServers": ice_servers()},
    media_stream_constraints={"audio": True, "video": False},
)
try:
    ctx = webrtc_streamer(translations={"start": "Start Monitoring", "stop": "Stop Monitoring"}, **options)
except TypeError:  # older streamlit-webrtc without custom button labels
    ctx = webrtc_streamer(**options)

status_ph = st.empty()
class_ph = st.empty()
st.subheader("Emergency alerts")
alert_ph = st.empty()
if st.button("Acknowledge alerts"):
    S.ack = len(S.alerts)
st.subheader("Detection history")
history_ph = st.empty()


def frame_to_mono(frame) -> np.ndarray:
    """Convert one browser audio frame to mono float32 in [-1, 1]."""
    arr = frame.to_ndarray()
    channels = len(frame.layout.channels)
    if frame.format.is_planar:
        mono = arr.mean(axis=0) if arr.ndim == 2 else arr
    else:
        mono = arr.reshape(-1, channels).mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        mono = mono / float(np.iinfo(arr.dtype).max + 1)
    return mono.astype(np.float32)


def analyse_if_due() -> None:
    """Classify the latest 3 s once enough new audio has arrived."""
    win, hop = int(WINDOW_S * S.sr), int(HOP_S * S.sr)
    if len(S.buf) < win or S.fresh < hop:
        return
    S.fresh = 0
    window = S.buf[-win:]
    S.windows += 1
    rms = float(np.sqrt(np.mean(np.square(window))))
    peak = float(np.max(np.abs(window)))
    if rms < QUIET_RMS and peak < QUIET_PEAK:         # near-silence is skipped
        S.label, S.conf, S.hits = "silence", 0.0, 0
        return
    label, conf, _ = predict_audio(window, bundle, S.sr)   # the real trained model
    S.label, S.conf = label, float(conf)
    is_hit = label in ALERT_CLASSES and conf >= threshold
    S.hits = S.hits + 1 if is_hit else 0
    if S.hits >= confirm and time.monotonic() - S.last_alert >= COOLDOWN_S:
        S.last_alert = time.monotonic()
        S.hits = 0
        S.alerts.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "class": label, "confidence": f"{conf:.1%}"})


def render(active: bool) -> None:
    if active:
        status_ph.success(f"Microphone status: Active  |  Analysed windows: {S.windows}")
    else:
        status_ph.info("Microphone status: Inactive")
    with class_ph.container():
        st.subheader("Current classification")
        left, right = st.columns(2)
        left.metric("Predicted category", S.label)
        right.metric("Confidence", f"{S.conf:.1%}")
        st.progress(min(max(S.conf, 0.0), 1.0))
    pending = S.alerts[S.ack:]
    if pending:
        newest = pending[-1]
        alert_ph.error(f"POSSIBLE {newest['class'].upper()} ({newest['confidence']}) at {newest['time']}. "
                       f"{len(pending)} unacknowledged alert(s). A human must confirm.")
    else:
        alert_ph.write("No unacknowledged high-confidence alerts.")
    if S.alerts:
        history_ph.dataframe(pd.DataFrame(S.alerts[::-1]), use_container_width=True, hide_index=True)
    else:
        history_ph.write("Confirmed detections will appear here.")


render(active=bool(ctx.state.playing))

# ---------------- continuous loop: runs while the microphone is streaming ----------------
while True:
    receiver = ctx.audio_receiver
    if receiver is None:                 # not started yet, or stopped
        break
    try:
        frames = receiver.get_frames(timeout=1)
    except queue.Empty:
        if not ctx.state.playing:
            break
        render(active=True)
        continue
    for frame in frames:
        if frame.sample_rate != S.sr:    # new stream or rate change: start a fresh buffer
            S.sr, S.buf, S.fresh = frame.sample_rate, np.zeros(0, dtype=np.float32), 0
        mono = frame_to_mono(frame)
        S.buf = np.concatenate([S.buf, mono])[-int(WINDOW_S * S.sr):]
        S.fresh += mono.size
    analyse_if_due()
    render(active=True)