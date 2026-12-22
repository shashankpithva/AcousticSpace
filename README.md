# AcousticSpace

A prototype for spotting deepfake audio by how the room echoes, not only by the voice.

![A voice spreads through a room, and each wall sends back an echo](docs/room.svg)

The idea: a real recording carries the echo of the room it was made in. A generated voice often has no echo, or one that doesn't fit the place it claims to be from.

## What's built

- **Audio pipeline** (Librosa). Turns every clip into 4 seconds of mono sound at 16 kHz, with silence trimmed and the volume evened out.
- **Echo measurements.** Estimates how long the sound takes to fade (RT60), and how much of it arrives directly instead of off the walls (direct-to-reverberant ratio). They don't work on speech yet: see [Known limits](#known-limits).
- **Baseline model** (PyTorch). A small CNN that looks at a clip's spectrogram and says real or fake.
- **Evaluation.** Accuracy, precision, recall, F1, a confusion matrix and the equal error rate, the usual score for spoof detection.
- **Dashboard** (FastAPI, React, TypeScript, Wavesurfer.js). Drop in a clip, play it back, and see the verdict next to the echo measurements.

Still being merged from the [`Divya` branch](https://github.com/shashankpithva/AcousticSpace/pull/1): a fine-tuned Audio Spectrogram Transformer, breathing and speech-rhythm checks, and a score for each second of a clip.

## Run it

You need Python 3.12 (3.13 won't work with the PyTorch version used here) and Node.js 20 or newer.

> [!NOTE]
> `main` is in the middle of a merge: its API needs three files that are still on the `Divya` branch. These steps use the last version that runs from start to finish.

**1. Train the baseline on demo clips.** This takes about a minute once everything is installed.

```bash
git clone https://github.com/shashankpithva/AcousticSpace.git
cd AcousticSpace
git checkout 8aa9c96
cd backend
python3.12 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/make_dummy_dataset.py --out data/dataset --n 40
python scripts/extract_features.py --dataset data/dataset --out data/features
python -m ml.train --features data/features --epochs 10
python -m ml.evaluate --features data/features
```

The demo clips are plain tones, with and without a synthetic echo, so they're easy to tell apart. A perfect score on them only shows that the steps work.

**2. Start the API**

```bash
uvicorn app.main:app --port 8000
```

**3. Start the dashboard**, in a second terminal

```bash
cd AcousticSpace/frontend
npm install
npm run dev
```

Open http://localhost:5173 and drop in a clip from `backend/data/dataset`.

### Train on real recordings

1. Download `LA.zip`, the Logical Access part of [ASVspoof 2019](https://datashare.ed.ac.uk/handle/10283/3336), and unzip it.
2. The next command reads only one label file. In `LA/ASVspoof2019_LA_cm_protocols`, keep `ASVspoof2019.LA.cm.train.trn.txt` and move the others somewhere else.
3. Empty `data/dataset` and `data/features`, then sort the clips into real and fake:

   ```bash
   python scripts/prepare_dataset.py --src /path/to/LA --out data/dataset
   ```

4. Run the last three commands of step 1 again.

There's more about the model in [backend/ml/README.md](backend/ml/README.md).

## Known limits

- **No results on real recordings yet.** The code to train and evaluate on ASVspoof 2019 is here, but there are no scores from it, and no trained model on `main`.
- **The echo measurements don't work on speech yet.** The fade time is right for a short burst of noise: 0.46 seconds with a synthetic echo, 0.04 without. On 12 spoken sentences, it was about 3.1 seconds either way.
- **The model doesn't use those measurements.** It works from the spectrogram alone. The dashboard shows them next to its verdict.
- **The dashboard's spectrogram panel is a placeholder.** It shows the size of the spectrogram, not the picture.

Made by a team of three. The [commit history](https://github.com/shashankpithva/AcousticSpace/commits/main) shows who did what.
