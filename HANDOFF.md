# HANDOFF.md — last updated: Phase 4 v4 (Kaggle-primary retraining, multi-person model)

## Status

**Phase 4 (training) — DONE, REWORKED.** The original v1 model
(single session, dev's hand only) was retrained twice in this
session and the final v4 model is now exported to
`public/models/classifier/`.

**Final model: v4** — trained on
`training/kaggle_landmarks_raw.csv` (jaisuryaprabu, ~2,200
MediaPipe-landmark samples from multiple signers, all 26 letters) +
`training/exported_samples.csv` (the developer's 780 original
samples, retained as a smaller secondary boost). 10x augmentation
(rotations + noise + scale jitter) applied to training rows only;
both populations have their own held-out validation sets.

**Next phase to run: Phase 8 — Deploy + cross-device test**
(Vercel HTTPS URL, verified on a real phone, ideally with a
non-developer signer since the model is now multi-person-trained
and that's the population a judge will be).

**Critical gap (unchanged from the previous handoff, now MORE
urgent):** no live-browser test of the v4 model has happened yet.
All numbers below are offline holdout metrics. The next session's
first action should be `npm install && npm run dev` and at minimum
signing all 26 letters once before deploying.

## Offline evaluation numbers (v4)

Both held-out sets were never seen during training.

| Set | Clean acc | Stress acc (2x training aug) | Mean conf (stress) | % ≥ 0.75 (stress) |
|---|---|---|---|---|
| Kaggle holdout (other signers) | **0.9968** | **0.9554** | 0.95 | 93.3% |
| User holdout (developer's hand) | **0.9936** | **0.9679** | 0.92 | 89.1% |

Per-letter stress-test errors are now down to four letters
(F→B, M↔S, Z→D, 1-2 samples each) on the user holdout, and a
single T→A confusion on the Kaggle holdout. Compare to the v1
confusion list (C↔O, D↔M, M↔N↔S, P↔Q, U→K) — those are essentially
eliminated.

## File manifest (all files in the project)

### Application code (unchanged this session)
- Standard Vite+React+TS scaffold — unchanged since Phase 0
- `package.json` — unchanged since Phase 1
- `vite.config.ts`, `tsconfig.*.json` — unchanged
- `src/main.tsx`, `src/App.tsx`, `src/index.css` — unchanged since
  Phase 7
- `src/ml/features.ts` — unchanged since Phase 2 (the single
  source of truth for landmark normalization, do not re-derive)
- `src/ml/classifier.ts`, `src/ml/inference.ts`,
  `src/ml/constants.ts`, `src/ml/drawLandmarks.ts` — unchanged
  since Phase 5-6
- `src/hooks/useHandLandmarker.ts`, `src/hooks/usePredictionEngine.ts`
  — unchanged since Phase 7
- `src/pages/Home.tsx`, `ModeSelect.tsx`, `Practice.tsx`,
  `Challenge.tsx`, `Record.tsx` — unchanged since Phase 7
- `index.html` — title updated to "ISL Fingerspelling Tutor" in
  Phase 7 cleanup
- `.oxlintrc.json`, `.gitignore` — unchanged

### Application code CHANGED this session
- `README.md` — **REPLACED.** "Scope notes" now reflects the
  v4 multi-signer reality (Kaggle + developer samples, both
  hands work, real holdout numbers); the "Retraining" section
  now documents the Kaggle data source and the offline
  normalization port. Still has the `**Live demo:**
  _add your deployed URL here_` placeholder that must be filled
  in once Phase 8 is done.

### Training data
- `training/exported_samples.csv` — **unchanged** since Phase 4
  (the developer's 780 samples, 30 per letter)
- `training/kaggle_landmarks_raw.csv` — **NEW this session**,
  downloaded from
  https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks
  Raw MediaPipe x/y/z coords in image space (NOT wrist-relative
  or scale-normalized — the training script normalizes them
  through the same logic as `src/ml/features.ts` before they're
  fed to the model). 2,203 rows × 63 features + label, with
  'del' and 'space' extra labels filtered out at load time.
  Original ~2.7 MB.

### Training scripts
- `training/train.py` — **REPLACED this session.** Now identical
  to `train_v4.py` (Kaggle-primary retraining, augmentation,
  dual-population evaluation, TF.js export, keras model copy for
  re-verification). The README's "rerun `training/train.py`"
  instruction still works.
- `training/train_v4.py` — **NEW.** Identical to `train.py`
  (kept as a backup / reference for the exact data strategy
  used this session).
- `training/verify_tfjs.py` — **NEW.** Loads the exported
  `model.json` + bin shard, checks byte-level match against
  re-exporting from the keras copy, runs a smoke test
  prediction, and asserts no NaN/Inf in the weights. Run
  after any retrain to catch a broken export before
  pushing to the browser.
- `training/full_eval.py` — **NEW.** Standalone evaluation that
  loads the exported keras copy and reports clean + stress-test
  accuracy on the developer's own holdout. Useful as a quick
  smoke test after retraining.
- `training/inspect_data.py` — **NEW.** Inspects
  `exported_samples.csv` for per-class feature variance,
  centroid spread, closest inter-class pairs, and degenerate
  (all-zero) rows. Diagnosed the "narrow data" problem this
  session — see "Key decisions" below.

### Training scripts DELETED this session
- `training/train_v2.py` — intermediate, dev-data + augmentation
  only. Replaced by v4.
- `training/train_v3.py` — intermediate, dev-data + Kaggle +
  augmentation, but the proportions and the per-class feature
  distributions made cross-user variance hurt dev-specific
  precision. Replaced by v4.
- `training/multi_seed.py` — explored but proved
  counterproductive: stress-test variability is from the random
  stress perturbations, not the model. Running multiple seeds
  and picking the best is gaming a noisy metric, not improving
  the model.
- `training/stress_test.py` — superseded by the in-line stress
  test inside `train_v4.py` and the standalone `full_eval.py`.
- `training/kaggle_landmarks_v2.csv` — accidentally downloaded
  granthgaurav's image-based dataset (64 MB ZIP, not landmarks);
  deleted as soon as the file type was identified.

### Exported model (in `public/models/classifier/`)
- `model.json` — **REWRITTEN this session** (v4 architecture:
  InputLayer → Dense(256, relu) → Dropout(0.4) → Dense(128, relu)
  → Dropout(0.3) → Dense(64, relu) → Dropout(0.2) →
  Dense(26, softmax). ~4 KB.)
- `group1-shard1of1.bin` — **REWRITTEN this session** (v4
  weights, 237 KB. Byte-for-byte matches the keras re-export.)
- `labels.json` — **unchanged** (26 letters A–Z, same as v1)
- `model.keras` — **NEW this session** (747 KB, full native
  keras model saved alongside the TF.js export so the
  verification scripts can re-derive the weights without
  re-training; not loaded by the browser, just kept for
  re-verification after future retrainings).

## Files to attach when starting the next session
- This `HANDOFF.md`
- `BUILDING_GUIDE.md` (from the prior session, not in this zip)
- `package.json` (Vercel needs the build command + output dir
  it specifies)
- `vite.config.ts` (any base-path settings)
- `training/train.py` (so the next session knows the exact
  data strategy and can re-run it without re-deriving)
- `public/models/classifier/model.json` and
  `public/models/classifier/group1-shard1of1.bin` (only if
  the next session is going to verify / re-export)
- No page/component files should be needed unless the next
  session is doing UI work

## Key decisions / deviations from BUILDING_GUIDE.md
- **Carry-over:** the locked 63-feature normalization spec, the
  MediaPipe Hand Landmarker + TF.js stack, the no-backend
  constraint, the ISL/ASL-chart alphabet choice, the right-hand
  mirror logic, and the "only a correct match advances the
  round" Challenge design are all unchanged.
- **NEW this session — data strategy reversal.** The original
  training data strategy was "train on the developer's hand
  only, then optionally add more." After this session, the
  data strategy is "train on multi-signer data, with the
  developer's samples as a small secondary boost." This
  reflects the clarified product requirement: the app is for
  other people too (hackathon judges, anyone who opens the
  link), not just the developer. The Kaggle
  jaisuryaprabu/sign-language-landmarks dataset (~2,200 raw
  MediaPipe-landmark samples, all 26 letters, multiple
  signers) was identified as a near-perfect match for the
  project's feature vector shape and is now bundled in the
  repo. Aware of the risk: the developer now has 780 samples
  out of ~3,000 total — still meaningful influence, but
  the model is no longer "his" model.
- **NEW this session — Kaggle → features.ts port is
  centralized in `train.py` only.** The offline normalization
  of the Kaggle rows uses a NumPy port of
  `normalizeHandLandmarks`. Per the BUILDING_GUIDE, this is
  the single highest-risk mistake in the project (silent
  train/inference mismatch). To minimize risk, that NumPy
  port is kept as a *single function* in `train.py` only
  (`normalize_landmarks`), with a docstring explicitly noting
  it's a port of `src/ml/features.ts`. Do not re-derive
  this math elsewhere.
- **NEW this session — model architecture widened.** v1 was
  Dense(128) → Dropout(0.2) → Dense(64) → Dense(26). v4 is
  Dense(256) → Dropout(0.4) → Dense(128) → Dropout(0.3) →
  Dense(64) → Dropout(0.2) → Dense(26) to absorb the
  additional cross-signer variation. ~18k → ~50k params. The
  TF.js shard is 237 KB, comfortably small.
- **Tried-and-rejected — v3 (dev-data + Kaggle mixed).** First
  v3 attempt put the dev data on equal footing with the Kaggle
  data and got 89% stress accuracy — *worse* than the
  dev-only v2. Cross-user variance was diluting
  dev-specific precision. v4 rebalances this by making Kaggle
  the primary data and the dev data a smaller boost.
- **No deviation from the locked 63-feature spec or from
  features.ts itself.** All normalization in the app still
  flows through `src/ml/features.ts` exactly as before.

## Known issues / risks for the next session to know about

- **v4 has never been tested in a real browser.** All numbers
  above are offline holdout metrics. The next session's first
  concrete action must be `npm install && npm run dev`, sign
  the alphabet at least once, and (ideally) have a
  non-developer try it. If real-browser accuracy is much worse
  than the 95-97% holdout, the most likely cause is the
  browser pipeline (MediaPipe handedness detection, camera
  framing, lighting), not the model itself — but it should
  be verified.
- **The cross-device Challenge round has still never been run
  end-to-end** (flagged in the prior handoff, still
  unflagged). Cheap to do, should not be skipped again.
- **`TRAINED_HAND = "Right"` and the mirror logic in
  `usePredictionEngine.ts` is now slightly redundant** — the
  v4 model was trained on multi-signer data so it already
  handles both hands. The mirror still fires and works fine
  (it's a coordinate transform, not a learning-time
  constraint), but if a left-handed user has MediaPipe
  mis-classify their hand as right, the mirror won't fire.
  Currently considered low risk; the model is robust enough
  to absorb the wrong-handedness case. If it bites in
  testing, the fix is to also try the mirrored version of
  every frame and let the temporal smoother pick the
  consistent one.
- **README still has the `**Live demo:** _add your deployed
  URL here_` placeholder** — trivial to forget once
  deploying.
- **`usePredictionEngine` reloads the MediaPipe model fresh
  every time a component using it mounts** (unchanged from
  Phase 6, low priority, only visible if a user navigates
  between Practice and Challenge rapidly).
- **Carried-over platform note:** Windows 10 + Node 22.11
  `EBADENGINE` warnings are cosmetic/harmless; Vite pinned to
  6.x, don't upgrade.

## Real-world test results this session
- **No live-browser testing happened this session.** This was
  an offline retraining session.
- Verified mechanically (not by the user): `verify_tfjs.py`
  confirms the exported model.json + bin shard match the
  keras re-export byte-for-byte, no NaN/Inf in weights,
  forward pass works.
- **All numbers in this handoff are offline holdout metrics,
  not live-camera observations.** Treat the 95-97% as a
  ceiling, not a guarantee.
