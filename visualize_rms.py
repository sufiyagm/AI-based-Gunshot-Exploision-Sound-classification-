import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

audio, sr = librosa.load(audio_path, sr=None)

rms = librosa.feature.rms(
    y=audio,
    frame_length=1024,
    hop_length=512
)[0]

times = librosa.frames_to_time(
    np.arange(len(rms)),
    sr=sr,
    hop_length=512
)

plt.figure(figsize=(12, 4))
plt.plot(times, rms)

plt.title("Audio RMS Energy")
plt.xlabel("Time (seconds)")
plt.ylabel("RMS Energy")
plt.grid()
plt.tight_layout()
plt.show()