import soundfile as sf
import matplotlib.pyplot as plt
import numpy as np

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

audio, sr = sf.read(audio_path)

time = np.arange(len(audio)) / sr

plt.figure(figsize=(12, 4))
plt.plot(time, audio)

plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.grid()
plt.tight_layout()
plt.show()