import librosa
import numpy as np

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

# Load audio
audio, sr = librosa.load(audio_path, sr=None)

# Extract 13 MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=13
)

print("MFCC Extraction Successful!")
print("---------------------------")
print("MFCC Shape:", mfcc.shape)
print("Number of MFCC Features:", mfcc.shape[0])
print("Sample Values:")
print(mfcc[:, :5])