import pandas as pd
import soundfile as sf
from pathlib import Path

df = pd.read_csv("data/raw/esc50/meta/esc50.csv")

audio_folder = Path("data/raw/esc50/audio")

sample_rates = set()
durations = set()
channels = set()

for filename in df["filename"]:
    audio, sr = sf.read(audio_folder / filename)

    sample_rates.add(sr)
    durations.add(round(len(audio) / sr, 2))
    channels.add(1 if audio.ndim == 1 else audio.shape[1])

print("Unique sample rates:", sample_rates)
print("Unique durations:", durations)
print("Unique channel counts:", channels)