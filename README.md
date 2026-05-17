# ISL · GujaText — Indian Sign Language to English / Gujarati

Real-time, single-page web app that recognises Indian Sign Language (ISL)
fingerspelling alphabet (A–Z) from a webcam, builds words/sentences from the
detected letters, and translates them into Gujarati with text-to-speech.

The recognition model is a small MLP that runs **entirely in the browser** via
TensorFlow.js — no backend, no server, no upload of any video frames.

🔗 **Live demo:** https://web-uzyrlyau.devinapps.com

## How it works

```
 webcam frame ──▶ MediaPipe Hands ──▶ 21 (x, y) landmarks
                                          │
                              wrist-relative + max-abs normalise
                                          │
                                  42-float feature vector
                                          │
                              MLP classifier (TensorFlow.js)
                                          │
                            5-frame buffer + 85 % confidence gate
                                          │
                              dominant letter → output text
                                          │
                            Gujarati translation + TTS speech
```

## Features

- **Translate tab** — live webcam, real-time letter prediction, builds words,
  Speak / Space / Backspace / Clear / Copy controls.
- **Learn tab** — practise individual letters; hold the gesture for 10 frames
  to "pass" with audible feedback.
- **Demo tab** — animated walkthrough (HELLO / INDIA / digits), bidirectional
  English ⇄ Gujarati translator, latency benchmark.
- All UI strings + Gujarati glyph table preserved from the original prototype.
- 100 % client-side: no frames leave the browser.

## Repository layout

```
.
├── web/                      # The deployable static site
│   ├── index.html            # All UI + JS (single file)
│   └── model/                # TensorFlow.js model (model.json + weights + labels)
├── scripts/                  # Training pipeline (Python)
│   ├── extract_landmarks.py  # images/<class>/*.jpg  → CSV of 42-dim features
│   ├── augment_landmarks.py  # Geometric augmentation on the landmark CSV
│   ├── train_classifier.py   # Trains the Keras MLP, saves model.keras + labels.json
│   └── convert_to_tfjs.py    # Keras model.keras  → web/model/model.json
├── model/                    # Trained Keras artefacts (model.keras, labels.json, training_report.json)
├── data/                     # Generated landmark CSVs (gitignored except for the final one)
└── README.md
```

## Running the web app locally

```bash
cd web
python3 -m http.server 8088
# open http://localhost:8088 in Chrome / Edge / Firefox
```

The app needs camera permission and a modern browser. No build step required.

## Re-training the model from scratch

1. Set up a Python virtual env and install deps:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Get the ISL fingerspelling image dataset. The current model uses Kaggle's
   [`prathumarikeri/indian-sign-language-isl`](https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl).
   With Kaggle credentials configured (`~/.kaggle/kaggle.json`):

   ```bash
   pip install kaggle
   kaggle datasets download -d prathumarikeri/indian-sign-language-isl --unzip -p data/raw
   # → data/raw/Indian/<A..Z, 1..9>/<files>.jpg
   ```

3. Extract MediaPipe landmarks (~30 min on CPU for 42 k images):

   ```bash
   python scripts/extract_landmarks.py \
       --images data/raw/Indian \
       --out data/landmarks.csv
   ```

4. (Optional) Filter to a subset of classes — the default trains on
   all 35 classes (A–Z + 1–9):

   ```bash
   # Train on all 35 classes (default):
   python scripts/train_classifier.py \
       --csv data/landmarks.csv \
       --out model \
       --epochs 60 --batch 256

   # Or train on letters only (drops digits 1–9):
   head -1 data/landmarks.csv > data/landmarks_az.csv
   awk -F',' 'NR>1 && $1 ~ /^[A-Z]$/ && NF==43' \
       data/landmarks.csv >> data/landmarks_az.csv
   python scripts/train_classifier.py \
       --csv data/landmarks_az.csv \
       --out model \
       --epochs 60 --batch 256
   ```

5. Convert to TensorFlow.js:

   ```bash
   python scripts/convert_to_tfjs.py \
       --keras model/model.keras \
       --labels model/labels.json \
       --out web/model
   python scripts/fix_tfjs_modeljson.py \
       --in  web/model/model.json \
       --out web/model/model.json
   ```

   The `fix_tfjs_modeljson.py` step rewrites the model.json from Keras 3 to
   Keras 2-compatible JSON so it loads in `@tensorflow/tfjs` 4.x in the
   browser (Keras 3 emits `batch_shape`, new `inbound_nodes`, and L2 reg
   schemas that TFJS doesn't understand yet).

6. Reload the page — `web/model/model.json` is fetched on load; the badge in
   the "How it works" panel turns green when the model is ready.

### (Optional) Augmenting smaller datasets

If the dataset is small or unbalanced, run:

```bash
python scripts/augment_landmarks.py \
    --csv data/landmarks_az.csv \
    --out data/landmarks_aug.csv \
    --multiplier 5
```

…then point `train_classifier.py --csv` at `data/landmarks_aug.csv`.
Random rotation, scale, mirror, and Gaussian noise are applied in landmark
space, with re-normalisation so the augmented samples remain comparable to
the originals.

## Current model

| metric            | value |
| ----------------- | ----- |
| classes           | 35 (A–Z + 1–9) |
| input             | 42 floats (21 landmarks × 2 coords) |
| architecture      | Dense(256) → Dropout(0.4) → Dense(128) → Dropout(0.3) → Dense(64) → Dropout(0.2) → Softmax(35) |
| parameters        | ~58 k |
| training samples  | ~42 k landmark vectors (98.2 % MediaPipe detection on 42 745 raw images) |
| **test accuracy** | **99.92 %** (6 294 / 6 299) |
| inference latency | < 5 ms in-browser (CPU) |

Per-class precision/recall is ≥ 99 % across all 35 classes
(see `model/training_report.json`).

The dataset is the public Kaggle release
[`prathumarikeri/indian-sign-language-isl`](https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl)
(CC-BY-SA-4.0). It ships ~1 200 images per class A–Z + 1–9, cleanly framed,
which is why MediaPipe Hands hits a 98.2 % detection rate on it.

### Known limitations

- **No "0"** — the Kaggle dataset only ships digits 1–9. The `0` tile was
  removed from the Learn-tab grid so users can't pick a class the model
  hasn't seen.
- **Single-handed** signs — true ISL alphabet is mostly two-handed; the
  Kaggle dataset (and most public ones) uses simplified one-handed
  fingerspelling.
- **Held-position signs (J)** can drop accuracy in real-time because they
  involve motion, and the model only sees a single static frame at a time.
- 99.9 % on the held-out test split is the in-distribution number. Real
  webcam users may see somewhat lower accuracy depending on lighting,
  background, hand orientation, and how closely their gesture geometry
  matches the dataset signers.

## License

MIT — see `LICENSE`.

## Credits

- Original UI prototype by Mohd Rumman Khan (`Rumman963`)
- ISL alphabet image data:
  [Kaggle — Indian Sign Language (ISL) by Prathum Arikeri](https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl)
  (CC-BY-SA-4.0)
- Hand tracking: Google [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- Browser inference: [TensorFlow.js](https://www.tensorflow.org/js)
