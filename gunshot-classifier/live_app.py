"""Streamlit interface for local real-time acoustic monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.config import ALERT_CONFIDENCE_THRESHOLD, CLASS_NAMES, LIVE_MODEL_PATH
from src.live import LiveMonitor, list_input_devices


@st.cache_resource
def load_model(path: str) -> dict[str, Any]:
    """Load a trained model once per Streamlit process."""
    bundle = joblib.load(path)
    classes = set(str(name) for name in bundle.get("classes", []))
    if classes != set(CLASS_NAMES):
        raise ValueError(
            "The saved model is not the required four-class model. "
            "Add training clips to all four folders, then run `python -m src.train`."
        )
    return bundle


st.set_page_config(
    page_title="Real-Time Acoustic Threat Monitor",
    page_icon="🔊",
    layout="wide",
)
st.title("Real-Time AI-Based Acoustic Threat Detection")
st.caption("Local microphone monitoring · 3-second rolling windows · about one analysis per second")
st.warning(
    "Academic prototype only — not a certified safety system. Predictions may be "
    "wrong, and a human must confirm every alert. Do not rely on this app for "
    "emergency response or personal safety."
)

current_monitor = st.session_state.get("live_monitor")
monitor_active = (
    current_monitor is not None and current_monitor.snapshot()["active"]
)

try:
    input_devices = list_input_devices()
except RuntimeError as error:
    input_devices = []
    st.error(str(error))

if not input_devices:
    st.error(
        "No microphone input device is available. Connect or enable a microphone, "
        "then restart or refresh this page."
    )
    selected_device = None
else:
    labels = {index: f"{name} (device {index})" for index, name in input_devices}
    selected_device = st.selectbox(
        "Microphone input",
        options=[index for index, _ in input_devices],
        format_func=lambda index: labels[index],
        disabled=monitor_active,
        help="sounddevice uses a microphone attached to the computer running Streamlit.",
    )

alert_confidence_threshold = st.slider(
    "Alert confidence threshold",
    min_value=0.0,
    max_value=1.0,
    value=ALERT_CONFIDENCE_THRESHOLD,
    step=0.05,
    format="%.2f",
    disabled=monitor_active,
    help="Gunshot or explosion must meet this threshold in two consecutive windows.",
)
st.caption(
    "Only gunshot and explosion can raise alerts; confirmed alerts have a "
    "10-second cooldown. Vehicle and ambient predictions never alert."
)

model_bundle: dict[str, Any] | None = None
if not Path(LIVE_MODEL_PATH).is_file():
    st.error(
        "No trained model was found. Add clips for gunshot, explosion, vehicle, and "
        "ambient to the matching data folders, then run `python -m src.train`."
    )
else:
    try:
        model_bundle = load_model(str(LIVE_MODEL_PATH))
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Cannot use the saved model for live monitoring: {error}")

    if st.button(
        "Start Monitoring",
        type="primary",
        disabled=selected_device is None or model_bundle is None or monitor_active,
        use_container_width=True,
    ):
        try:
            if model_bundle is None:
                raise ValueError("A valid four-class model is required.")
            monitor = LiveMonitor(
                model_bundle,
                device=selected_device,
                confidence_threshold=alert_confidence_threshold,
            )
            monitor.start()
            st.session_state["live_monitor"] = monitor
            st.session_state.pop("live_start_error", None)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            st.session_state["live_start_error"] = str(error)
    if st.session_state.get("live_start_error"):
        st.error(st.session_state["live_start_error"])

    @st.fragment(run_every="1s")
    def show_monitor_status() -> None:
        """Refresh status and detection history without blocking capture."""
        monitor = st.session_state.get("live_monitor")
        if monitor is None:
            st.info("Monitoring is inactive. Choose a microphone and press Start.")
            return

        snapshot = monitor.snapshot()
        if snapshot["active"]:
            st.success("Microphone status: Active")
        else:
            st.info("Microphone status: Inactive")

        stop_column, detail_column = st.columns((1, 3))
        with stop_column:
            if st.button(
                "Stop Monitoring",
                disabled=not snapshot["active"],
                use_container_width=True,
            ):
                monitor.stop()
                snapshot = monitor.snapshot()
        with detail_column:
            st.caption(
                f"Analyzed windows: {snapshot['processed_windows']} · "
                f"Audio blocks dropped: {snapshot['dropped_audio_blocks']}"
            )

        if snapshot["error"]:
            st.error(snapshot["error"])
        if snapshot["warning"]:
            st.warning(f"Microphone audio warning: {snapshot['warning']}")

        st.subheader("Current classification")
        result_column, confidence_column = st.columns(2)
        result_column.metric("Predicted category", snapshot["classification"])
        confidence_column.metric("Confidence", f"{snapshot['confidence']:.1%}")
        st.progress(min(max(float(snapshot["confidence"]), 0.0), 1.0))

        st.subheader("Emergency alerts")
        pending_alerts = [
            alert for alert in snapshot["alerts"] if alert["status"] == "Pending"
        ]
        if not pending_alerts:
            st.caption("No unacknowledged high-confidence alerts.")
        for alert in reversed(pending_alerts):
            st.error(
                f"{alert['category'].upper()} alert · {alert['timestamp']} · "
                f"{float(alert['confidence']):.1%} confidence · "
                f"Audio: {alert['audio_file']}"
            )
            acknowledge_column, dismiss_column = st.columns(2)
            try:
                if acknowledge_column.button(
                    "Acknowledge",
                    key=f"ack_{alert['id']}",
                ):
                    monitor.set_alert_status(alert["id"], "Acknowledged")
                    st.rerun(scope="fragment")
                if dismiss_column.button(
                    "Dismiss",
                    key=f"dismiss_{alert['id']}",
                ):
                    monitor.set_alert_status(alert["id"], "Dismissed")
                    st.rerun(scope="fragment")
            except (OSError, ValueError) as error:
                st.error(f"Could not update alert status: {error}")

        st.subheader("Detection history")
        if snapshot["alerts"]:
            history = pd.DataFrame(snapshot["alerts"])
            history["confidence"] = history["confidence"].astype(float).map(
                lambda value: f"{value:.1%}"
            )
            st.dataframe(
                history[["timestamp", "category", "confidence", "status", "audio_file"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Confirmed detections will appear here and in reports/detections.csv.")

    show_monitor_status()
