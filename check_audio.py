import librosa
import numpy as np

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

audio, sr = librosa.load(audio_path, sr=None)

frame_length = 1024
hop_length = 512

rms = librosa.feature.rms(
    y=audio,
    frame_length=frame_length,
    hop_length=hop_length
)[0]

print("Total frames:", len(rms))
print("Minimum RMS:", np.min(rms))
print("Maximum RMS:", np.max(rms))
print("Average RMS:", np.mean(rms))
print("Frames with very low energy:", np.sum(rms < 0.001))