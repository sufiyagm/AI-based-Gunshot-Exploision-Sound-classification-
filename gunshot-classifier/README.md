# Real-Time AI-Based Acoustic Threat Detection and Alert System

A Python 3.10+ academic prototype that classifies short audio windows as
`gunshot`, `explosion`, `vehicle`, or `ambient`. It includes a file-upload demo,
training/evaluation/prediction command-line tools, and a separate live
microphone monitor. Every audio read and feature calculation uses librosa.

> **Safety disclaimer:** This is not a certified safety system. Predictions may
> be wrong. A human must confirm every alert. Do not rely on this prototype for
> emergency response or personal safety.

## Project layout

```text
gunshot-classifier/
  data/
    gunshot/
    explosion/
    vehicle/
    ambient/
  data_test/                  # Separate held-out evaluation clips
  detections/                 # Saved alert audio clips
  models/
    sound_classifier_4class.joblib  # Four-class model after real-data training
  reports/
    detections.csv
  src/
    alerts.py
    config.py
    dataset.py
    evaluate.py
    features.py
    live.py
    predict.py
    train.py
  tests/
  app.py
  live_app.py
  requirements.txt
```

Put audio clips in the matching class directory. Common formats including WAV,
FLAC, OGG, and MP3 are accepted. Clips are converted to mono, resampled to
22,050 Hz, normalized for loudness, then padded or trimmed to three seconds.
Unreadable files are skipped with a warning.

### Ambient labels and useful datasets

The project uses `ambient` for both the class label and folder name. Include
ordinary ambient/room audio and hard negatives such as fireworks, thunder, door
slams, and car backfires in `data/ambient/`.

For vehicle examples, investigate UrbanSound8K classes such as `car_horn` and
`engine_idling`, and ESC-50 classes such as `engine`, `car_horn`, and `train`.
Check each dataset's license and usage conditions, map labels carefully, and
listen to examples before placing them in `data/vehicle/`. Ensure vehicle
recordings are not also included in another class.

These are starting points, not guarantees of suitable training data or model
performance. Use varied recordings and recording environments. ESC-50 `dog`
and `siren` also map to `ambient`.

## Preparing downloaded datasets

Download and extract datasets yourself; `src.prepare_data` reads local files and
does not download anything:

- [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html): use
  `gun_shot` for gunshot, `car_horn` and `engine_idling` for vehicle, and
  `children_playing`, `dog_bark`, `street_music`, `air_conditioner`, `drilling`,
  `jackhammer`, and `siren` for ambient.
- [ESC-50](https://github.com/karolpiczak/ESC-50): vehicle uses `car_horn`,
  `engine`, and `train`; ambient uses `fireworks`, `thunderstorm`,
  `door_wood_knock`, `wind`, `rain`, `dog`, and `siren`.
- SESA (Zenodo record [3519845](https://zenodo.org/records/3519845), CC BY 4.0):
  its `gunshot` and `explosion` filename prefixes map to those classes;
  `casual` and `siren` map to ambient. SESA's existing `train/` and `test/`
  folders are kept separate. The `casual` recordings are retained as ambient
  hard negatives.
- Explosion recordings are required for the four-class model. Run
  `python -m src.fetch_explosion_clips` to fetch only the explosion-labelled
  clips from the small `tnnanh1005/audioset-ver-1` Hugging Face preview; the
  script records source/license details in `data_raw/explosion/SOURCES.txt`.
  This is a small preview, not a large AudioSet download. Optionally set
  `FREESOUND_API_KEY` and add `--freesound` to search Freesound for CC0/CC-BY
  previews under 30 seconds. Review its attribution entries. The preparation
  tool splits whole source files before making windows. Do not use generated
  or synthetic explosion samples.

The expected local source layouts are:

```text
.\datasets\UrbanSound8K\
.\data\raw\ESC-50-master\
.\datasets\SESA\               # original train/ and test/ folders
.\data_raw\explosion\           # downloaded explosion WAVs and SOURCES.txt
.\data\<class>\             # prepared training clips
.\data_test\<class>\        # separate held-out test clips
```

The tool maps the selected labels into `data/<class>/` and `data_test/<class>/`.
UrbanSound8K folds 1–9 go to training and fold 10 to test; ESC-50 folds 1–4 go
to training and fold 5 to test. SESA's `train/` and `test/` recordings retain
their original split. Files in those folders are identified by their filename
prefix (`casual`, `gunshot`, `explosion`, or `siren`). Files in the separate
`data_raw/explosion/` folder use a fixed-seed, approximately 80/20 split by
source file, before segmentation. Do not mix related recordings or segments
between the two folders.

From PowerShell in the project directory, preview the planned copies first:

```powershell
python -m src.prepare_data --urbansound .\datasets\UrbanSound8K --esc50 .\data\raw\ESC-50-master --sesa .\datasets\SESA --explosion-raw .\data_raw\explosion --max-train-per-class 300 --dry-run
```

The dry-run writes no files. It prints the planned counts for all four classes.
`--max-train-per-class 300` caps training only; it does not shrink any test
set. Ambient training samples are balanced across the available source labels
so hard-negative sources remain represented. Do not continue if explosion has
fewer than 60 training clips or 15 test clips; the tool reports these warnings.
Other classes are warned when below 100 training or 20 test clips. Once the
counts look right and you approve preparation, use the same command without
`--dry-run`. The legacy `--max-per-class` option can cap both splits and should
not be used when test counts must remain unchanged. `--max-windows-per-file`
defaults to 5. Never copy `data_test/` clips into `data/`. The tool refuses to
mix new preparation output into folders that already contain audio.

Check the prepared counts at any time:

```powershell
python -m src.prepare_data --count
```

The tool warns when explosion has fewer than 60 training clips or 15 test clips;
other classes are warned below 100 training or 20 test clips. It also warns
when training class sizes are badly imbalanced. These are minimum diagnostics,
not a guarantee of adequate evaluation data. Audio is loaded/resampled with
librosa to 22,050 Hz mono. Longer recordings are segmented into up to five
non-overlapping three-second windows centered around their loudest RMS
moments; silent or corrupt files are skipped with a warning.

Check the license and attribution terms for every recording. Freesound clips
can have different licenses; some uses are non-commercial only. Do not assume a
dataset label gives permission to redistribute its audio.

SESA attribution: Tito Spadini, *Sound Events for Surveillance Applications
(SESA) Dataset*, [Zenodo record 3519845](https://zenodo.org/records/3519845),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The recordings were originally collected from Freesound. Preserve this
attribution when using or sharing derived material.

## Setup

Run commands from the `gunshot-classifier` directory.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of
`python` in the commands below. `sounddevice` uses the microphone on the
computer running Streamlit; the operating system may ask for microphone access.
This project does not request browser microphone permission.

## Add data and train

The four-class model must have real training clips for all four classes. The
training command uses all clips under `data/`; it does not split those clips or
read from `data_test/`. The class-balanced RandomForest is saved separately as
`models/sound_classifier_4class.joblib`, leaving older model files unchanged.

```text
data/
  gunshot/
  explosion/
  vehicle/
  ambient/
```

After adding real data, train the replacement model:

```bash
python -m src.train
```

If a model already exists at the selected output path, training first preserves
it under a unique timestamped backup filename. Do not use synthetic/demo data
or augmentation for this real-audio project.

## Evaluate and predict from files

Evaluate only the separate prepared `data_test/` set and create PNG reports:

```bash
python -m src.evaluate
```

The report includes accuracy and per-class precision, recall, and F1. Accuracy
is the fraction of test clips classified correctly. Precision measures how
often a predicted class is right; recall measures how many true clips of a
class were found; F1 balances precision and recall. The confusion matrix shows
which classes were confused, including ambient hard negatives predicted as
gunshot or explosion. No metric is reported until this command is actually run
on the held-out test clips.

Predict one file or recursively scan a folder:

```bash
python -m src.predict --file data/vehicle/example.wav
python -m src.predict --folder data
```

Long files are analyzed in overlapping windows. Near-silent audio is skipped
before loudness normalization so quiet room noise is not amplified into a
prediction. Confidence is the model's score, not a calibrated probability.

## Streamlit apps

The existing upload page remains available:

```bash
streamlit run app.py
```

The live page captures locally from the selected microphone and analyzes
three-second windows with one-second steps:

```bash
streamlit run live_app.py
```

Select an input device, then press **Start Monitoring**. The first prediction
appears after three seconds of captured audio; later predictions update about
once per second. Capture and prediction run in a background thread so the page
can refresh. **Stop Monitoring** stops capture and does not request another
prediction.

The command-line monitor can list/select microphones too:

```powershell
python -m src.live --list-devices
python -m src.live --device 2
```

Replace `2` with a device index from the listing. Press Ctrl+C to stop.

Gunshot and explosion alerts require at least 70% model confidence in two
consecutive windows. A 10-second cooldown and an event latch limit repeated alerts.
Each confirmed alert includes its timestamp, is written to
`reports/detections.csv`, and saves its matching audio window in `detections/`.
Use Acknowledge or Dismiss to update the alert's recorded status. These defaults
are configurable in `src/config.py`; changing thresholds does not make the
model safer or more accurate.

### Live microphone test guide

1. Connect the intended microphone. In the live app's microphone selector,
   choose the device you want. If unsure, check the device name in your
   operating system's sound settings and try available input devices one at a
   time.
2. Use legally obtained, controlled audio samples from the four classes. Play
   recordings from speakers at a moderate, consistent volume near the
   microphone. Do not use real firearms, explosives, or fireworks, and avoid
   loud playback that could harm hearing.
3. Press **Start Monitoring** and wait at least three seconds. Confirm the
   status changes to Active, the analyzed-window count increases, and the
   classification/confidence values update approximately once per second.
   The counter advances after each completed window is passed through
   `predict_audio`; near-silent windows are intentionally skipped before model
   inference.
4. Play a sample from each class separately. Compare the displayed labels with
   the samples; a prediction can be wrong, especially with a small or
   unrepresentative training set.
5. To test alerts, use gunshot/explosion samples and check that two consecutive
   high-confidence windows are required, the alert shows a timestamp, and the
   WAV clip and CSV row are created. Continue monitoring to confirm the app
   remains active; repeated detections of that category should be limited by
   the cooldown.
6. Acknowledge and dismiss alerts and confirm their status in the history and
   CSV. Press **Stop Monitoring**; the status should become Inactive and the
   analyzed-window count should stop increasing. Stop does not trigger a final
   classification.
7. If no audio is captured, check the selected input device, OS microphone
   privacy settings, input level, and whether another application has exclusive
   access. Device/permission errors are shown on the page.

## Tests

```bash
python -m pytest -q
```

## Limitations

- Model quality depends on sufficient real recordings from varied sources;
  synthetic demo data is not a substitute.
- Laptop microphones, echo cancellation, automatic gain control, and noise
  suppression can alter or remove useful sound characteristics.
- Fireworks, backfires, construction, or other sharp sounds can cause false
  alarms. A human must verify every alert.
- Three-second windows can miss events near window boundaries or obscure brief
  sounds; the one-second overlap reduces but does not eliminate this risk.
- RandomForest confidence scores are not calibrated probabilities, and the
  configured alert threshold is not a safety guarantee.
- Local `sounddevice` capture works on the machine running Streamlit. A remotely
  hosted app that must access a visitor's browser microphone would need a
  browser-streaming solution such as `streamlit-webrtc`.
