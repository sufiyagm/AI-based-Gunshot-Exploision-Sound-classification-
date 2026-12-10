import soundfile as sf

audio_path = "data/raw/esc50/audio/1-100032-A-0.wav"

audio, sample_rate = sf.read(audio_path)

duration = len(audio) / sample_rate

print("Audio Information")
print("-----------------")
print("Sample Rate:", sample_rate, "Hz")
print("Duration:", duration, "seconds")
print("Audio Shape:", audio.shape)
print("Number of Channels:", 1 if audio.ndim == 1 else audio.shape[1])