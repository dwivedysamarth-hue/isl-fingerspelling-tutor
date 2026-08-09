# ISL Fingerspelling Tutor

A browser-only app that teaches and tests fingerspelling using your
webcam. Show it a target letter, sign it, and it tells you — in real
time, with no server, no account, and no data leaving your device.

**Live demo:** https://isl-fingerspelling-tutor.vercel.app
## What it does

The app shows a target letter (A–Z). You sign it in front of your
webcam. It classifies your hand shape live and gives instant feedback —
green check for correct, red X to try again — then moves to the next
letter.

Two modes:

- **Practice** — browse the alphabet freely at your own pace, with a
  letter strip and Prev/Next to jump around.
- **Challenge** — 10 random letters back to back, with a live score and
  streak counter, ending in a results screen.

## Why this exists

Fingerspelling practice tools that give real-time feedback on your
actual hand shape — not just a static reference chart — are rare, and
almost none of the existing ones run entirely client-side with no
backend or account required. This app does the whole pipeline, camera
to prediction, inside the browser tab.

## How it works

```
Browser camera (getUserMedia)
        ↓
MediaPipe Hand Landmarker  →  21 hand landmarks per frame
        ↓
Feature normalization      →  wrist-relative, scale-normalized, 63 numbers
        ↓
TensorFlow.js classifier   →  A–Z prediction + confidence
        ↓
Temporal smoothing         →  majority vote over the last 8 predictions
        ↓
Correct / try again feedback
```

Everything runs in-browser. There's no backend, no database, and no
account — camera frames are never uploaded anywhere. This is a deliberate
choice, not a missing piece: hand detection and classification both run
fast enough client-side that a server would only add latency, cost, and a
privacy trade-off with no upside for this use case. Challenge results
live only in memory for the current session; refreshing the page resets
them, which is intentional.

The 21 hand landmarks MediaPipe detects are normalized into a fixed
63-number feature vector (wrist-relative position, then scaled by hand
size) before being fed to the classifier. That exact normalization — in
`src/ml/features.ts` — is the one and only place this math is
implemented in the whole project; the same function is used both when
recording training data and during live inference, so there's no
train/inference mismatch.

## Running it locally

```bash
npm install
npm run dev
```

Open the printed `localhost` URL. Camera access requires either
`localhost` or an HTTPS deployment — `getUserMedia` silently refuses to
work over plain HTTP on any other host.

## Scope notes

- **Fingerspelling alphabet:** uses the standard one-handed
  ASL-chart-based alphabet (A–Z) rather than native two-handed ISL
  fingerspelling — a deliberate scope decision, not an oversight.
- **Handedness:** the classifier was trained on a multi-signer ASL
  landmark dataset (the jaisuryaprabu MediaPipe-landmark corpus on
  Kaggle) plus a small set of the developer's own samples, so it works
  for both right- and left-handed signers out of the box. The live
  pipeline additionally mirrors left-hand detections before
  classifying, as a belt-and-suspenders canonicalization step.
- **Accuracy:** measured on a held-out 15% of the multi-signer
  training set (signers the model never saw during training), the
  classifier reaches ~99.7% clean / ~95% under heavy angle
  perturbation. On the developer's own holdout it's 99.4% / 96.8%.
  In real-world use, accuracy depends on how cleanly the user can
  form the canonical chart shape; visually similar letter pairs
  (notably M/N/S, U/V) remain the most failure-prone.
- **Hand count:** the pipeline processes a single hand per frame
  (whichever MediaPipe Hand Landmarker ranks first). Show one hand
  at a time.

## Retraining the classifier

The current model is trained on a multi-signer landmark dataset
(`training/kaggle_landmarks_raw.csv`, ~2,200 samples across all 26
letters, downloaded from
[kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks](https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks))
plus the developer's own samples (`training/exported_samples.csv`).
The Kaggle rows are raw MediaPipe coordinates and are normalized
through the *same* logic that lives in `src/ml/features.ts` — the
training script does not re-derive the landmark math, it just ports
that one function to NumPy so the same transform is applied offline.

If you want to retrain (e.g. after recording more of your own
samples):

1. Run the app locally and visit `/record` (a dev-only route, not
   linked from the app's normal navigation).
2. Capture samples for each letter — aim for at least 20–30 samples
   per letter across a few different hand angles and distances from
   the camera.
3. Export the recorded samples as CSV from that page. The training
   script expects a CSV with a `label` column plus 63 numeric
   feature columns (the same 63-length normalized feature vector
   `src/ml/features.ts` produces). The dev recording page already
   produces this format; if you're adding your own CSV, follow the
   same shape.
4. Drop the CSV at `training/exported_samples.csv`, replacing the
   old one (or back it up first and average the rows in step 6 if
   you want to keep the developer's samples alongside your new
   ones).
5. From the project root:
   ```bash
   pip install numpy pandas scikit-learn tensorflow tf-keras
   python training/train.py
   ```
   This trains on the combined dataset and writes the updated model
   straight to `public/models/classifier/`.
6. Restart the dev server (or redeploy) to pick up the new model.

## Tech stack

React + TypeScript + Vite · `@mediapipe/tasks-vision` (Hand Landmarker)
· `@tensorflow/tfjs` · Python (offline training only, never deployed) ·
static hosting, no backend required.
