Real-Time AI-Based Acoustic Threat Detection and Alert System
A mini project that listens to a microphone continuously and classifies every few seconds of sound into four classes: gunshot, explosion, vehicle and ambient (normal sound). When it hears a gunshot or explosion with enough confidence, it raises an alert, logs it with a timestamp and saves the audio clip so a human can confirm it.

Disclaimer: This is an academic prototype, not a certified emergency or security system. Predictions can be wrong (missed events and false alarms). It must never replace established safety procedures, and every alert must be confirmed by a person.

Features
Live microphone monitoring, with no file upload needed
Audio processing and 119 features per window, all with librosa
Class-balanced Random Forest classifier (scikit-learn)
Alert logic that avoids spam: confidence threshold + consecutive hits + cooldown
Every alert is saved to a CSV log and as an audio clip for human review
Streamlit dashboard: Start/Stop buttons, mic status, class, confidence, alerts, history
Leak-free train/test preparation from public datasets
Automated tests (pytest)
