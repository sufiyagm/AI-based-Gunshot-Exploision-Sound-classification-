import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

audio, sr = sf.read(audio_path)

spectrogram = librosa.stft(audio)

spectrogram_db = librosa.amplitude_to_db(
    np.abs(spectrogram),
    ref=np.max
)

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    spectrogram_db,
    sr=sr,
    x_axis="time",
    y_axis="hz"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Audio Spectrogram")
plt.tight_layout()
plt.show()