import pandas as pd
from pathlib import Path

df = pd.read_csv("data/raw/esc50/meta/esc50.csv")

audio_folder = Path("data/raw/esc50/audio")

missing_files = []

for filename in df["filename"]:
    if not (audio_folder / filename).exists():
        missing_files.append(filename)

print("Total files in metadata:", len(df))
print("Missing audio files:", len(missing_files))

if len(missing_files) == 0:
    print("SUCCESS: All audio files are available!")
else:
    print("Missing files:")
    print(missing_files[:10])