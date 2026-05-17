# ISL GujaText

Indian Sign Language fingerspelling to English/Gujarati in the browser.

This project is a React/Vite web app that uses a webcam, MediaPipe Hands, and a
TensorFlow.js model to recognise one-handed ISL alphabet/digit gestures. It can
build recognised text, translate supported characters into Gujarati, and speak
the output with the browser text-to-speech engine.

Everything runs client-side. No camera frames are uploaded to a backend.

Live demo: https://web-uzyrlyau.devinapps.com

## Features

- Translate tab with live webcam recognition.
- Learn tab for practising individual gestures.
- Demo tab with sample words, digits, translation, and latency examples.
- English and Gujarati output modes.
- Browser-only inference using MediaPipe Hands and TensorFlow.js.
- Local model and assets served from `public/`.

## Current App Setup

The main app now runs through React/Vite:

```text
.
+-- index.html                 # Vite HTML entry
+-- package.json               # React/Vite scripts and dependencies
+-- public/
|   +-- assets/                # Images and calibration data used by the app
|   +-- model/                 # TensorFlow.js model files
+-- src/
|   +-- main.jsx               # React entry point
|   +-- App.jsx                # Mounts the converted legacy app
|   +-- legacy.html            # Markup converted from the old HTML body
|   +-- legacy.css             # CSS converted from the old HTML style block
|   +-- legacy.js              # Browser logic converted from the old script block
+-- scripts/                   # Python training/conversion pipeline
+-- model/                     # Keras model artifacts
+-- data/                      # Landmark data
+-- requirements.txt           # Python training dependencies
```

## Run Locally

Install Node dependencies once:

```bash
npm install
```

On Windows PowerShell, if `npm` is blocked by execution policy, use:

```powershell
npm.cmd install
```

Start the React dev server:

```bash
npm run dev
```

Or on Windows PowerShell:

```powershell
npm.cmd run dev
```

Open the local URL printed by Vite, usually:

```text
http://127.0.0.1:5173/
```

The app needs camera permission and a modern browser such as Chrome, Edge, or
Firefox.

## Build

Create a production build:

```bash
npm run build
```

Preview the production build locally:

```bash
npm run preview
```

Generated build output goes to `dist/` and is ignored by git.

## How Recognition Works

```text
webcam frame
  -> MediaPipe Hands
  -> 21 hand landmarks
  -> wrist-relative + max-abs normalised 42-float feature vector
  -> TensorFlow.js / calibration classifier
  -> frame buffering + confidence gate
  -> recognised character
  -> English/Gujarati output + speech
```

## Re-Training the Model

1. Create a Python virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```

2. Download the ISL fingerspelling dataset. The current model uses Kaggle's
   `prathumarikeri/indian-sign-language-isl` dataset.

   ```bash
   pip install kaggle
   kaggle datasets download -d prathumarikeri/indian-sign-language-isl --unzip -p data/raw
   ```

3. Extract MediaPipe landmarks:

   ```bash
   python scripts/extract_landmarks.py \
       --images data/raw/Indian \
       --out data/landmarks.csv
   ```

4. Train the classifier:

   ```bash
   python scripts/train_classifier.py \
       --csv data/landmarks.csv \
       --out model \
       --epochs 60 \
       --batch 256
   ```

5. Convert the Keras model to TensorFlow.js:

   ```bash
   python scripts/convert_to_tfjs.py \
       --keras model/model.keras \
       --labels model/labels.json \
       --out public/model

   python scripts/fix_tfjs_modeljson.py \
       --in public/model/model.json \
       --out public/model/model.json
   ```

6. Reload the React app. The model is loaded from `public/model/model.json`.

## Optional Data Augmentation

For smaller or unbalanced datasets:

```bash
python scripts/augment_landmarks.py \
    --csv data/landmarks.csv \
    --out data/landmarks_aug.csv \
    --multiplier 5
```

Then train using `data/landmarks_aug.csv`.

## Current Model

| Metric | Value |
| --- | --- |
| Classes | 35, A-Z plus digits 1-9 |
| Input | 42 floats, 21 landmarks x 2 coordinates |
| Architecture | Dense(256) -> Dropout(0.4) -> Dense(128) -> Dropout(0.3) -> Dense(64) -> Dropout(0.2) -> Softmax(35) |
| Parameters | About 58k |
| Training samples | About 42k landmark vectors |
| Test accuracy | 99.92% on the held-out test split |
| Inference latency | Less than 5 ms in-browser on typical CPU |

See `model/training_report.json` for detailed training metrics.

## Known Limitations

- The dataset includes digits 1-9, but not 0.
- The model is trained on simplified one-handed fingerspelling.
- Real webcam accuracy depends on lighting, background, hand position, and how
  closely the gesture matches the training data.
- Motion-heavy signs can be harder because the model reads one frame at a time.

## License

MIT. See `LICENSE`.

## Credits

- Original UI prototype by Rohit Yadav (`rohit1132yadav`).
- ISL alphabet image data: Kaggle Indian Sign Language dataset by Prathum Arikeri.
- Hand tracking: Google MediaPipe Hands.
- Browser inference: TensorFlow.js.
