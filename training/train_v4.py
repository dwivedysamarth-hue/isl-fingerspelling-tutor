"""
Phase 4 v4 — REVERSED DATA STRATEGY.

Previous versions assumed user-personalized (train on the user's
narrow data). The user clarified: this app is for OTHER PEOPLE too
(hackathon judges, anyone who opens the link). So:

  PRIMARY TRAINING DATA: Kaggle jaisuryaprabu (2203 samples,
    ~80/letter, multiple signers — represents the population the
    model will see in the wild).
  SECONDARY: user's own 780 samples (one person, helps the model
    not totally forget a single-hand recording style, but no longer
    dominates).

  VALIDATION: BOTH a Kaggle holdout (multi-person generalization)
    AND a user holdout (still works for the original dev).

  AUGMENTATION: broader than v2 because cross-hand variation is
    larger than within-hand variation — different finger length
    ratios, different MCP-to-MCP distances, etc.
"""
import json
import os

import numpy as np
import pandas as pd
import tf_keras as keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

USER_CSV = os.path.join("training", "exported_samples.csv")
KAGGLE_CSV = os.path.join("training", "kaggle_landmarks_raw.csv")
OUTPUT_DIR = os.path.join("public", "models", "classifier")
FEATURE_COUNT = 63
NUM_LANDMARKS = 21
RANDOM_SEED = 42

# Broader augmentation than v2 — we now need to absorb cross-person
# variation in hand geometry, not just within-hand pose variation.
ROT_Z_DEG = 20.0
ROT_X_DEG = 12.0
ROT_Y_DEG = 12.0
NOISE_STD = 0.03
SCALE_JITTER = 0.12
AUG_PER_SAMPLE = 10


def rotation_x(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

def rotation_y(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

def rotation_z(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def normalize_landmarks(landmarks_xyz: np.ndarray):
    """EXACT port of src/ml/features.ts normalizeHandLandmarks."""
    wrist = landmarks_xyz[0]
    middle_mcp = landmarks_xyz[9]
    diff = middle_mcp - wrist
    scale = float(np.sqrt((diff ** 2).sum()))
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    return ((landmarks_xyz - wrist) / scale).reshape(-1).astype(np.float32)


def augment_one(features, rng):
    pts = features.reshape(NUM_LANDMARKS, 3).copy()
    rx = rng.uniform(-ROT_X_DEG, ROT_X_DEG)
    ry = rng.uniform(-ROT_Y_DEG, ROT_Y_DEG)
    rz = rng.uniform(-ROT_Z_DEG, ROT_Z_DEG)
    R = rotation_z(rz) @ rotation_y(ry) @ rotation_x(rx)
    pts = pts @ R.T
    pts += rng.normal(0.0, NOISE_STD, size=pts.shape).astype(np.float32)
    pts *= rng.uniform(1.0 - SCALE_JITTER, 1.0 + SCALE_JITTER)
    return pts.reshape(-1)


def augment_set(X, y, n_per, seed):
    rng = np.random.default_rng(seed)
    out_X = [X]; out_y = [y]
    for _ in range(n_per):
        aug = np.stack([augment_one(x, rng) for x in X])
        out_X.append(aug); out_y.append(y.copy())
    return np.concatenate(out_X).astype(np.float32), np.concatenate(out_y)


def load_kaggle_normalized():
    df = pd.read_csv(KAGGLE_CSV)
    df = df[~df["label"].isin(["del", "space"])].reset_index(drop=True)
    feat_cols = [c for c in df.columns if c != "label"]
    X_raw = df[feat_cols].to_numpy(dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    out_X, out_y = [], []
    dropped = 0
    for row, label in zip(X_raw, df["label"].to_numpy()):
        normed = normalize_landmarks(row)
        if normed is None:
            dropped += 1; continue
        out_X.append(normed); out_y.append(label)
    print(f"  Kaggle loaded: {len(out_X)} samples (dropped {dropped} degenerate)")
    return np.stack(out_X), np.array(out_y)


def build_model(num_classes):
    model = keras.Sequential([
        keras.layers.Input(shape=(FEATURE_COUNT,)),
        keras.layers.Dense(256, activation="relu", name="dense"),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(128, activation="relu", name="dense_1"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu", name="dense_2"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(num_classes, activation="softmax", name="dense_3"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def export_tfjs_manual(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model_config = json.loads(model.to_json())
    weight_specs, weight_arrays = [], []
    for layer in model.layers:
        for w in layer.weights:
            arr = w.numpy().astype(np.float32)
            base = w.name.split(":")[0]
            if not base.startswith(layer.name):
                base = f"{layer.name}/{base.split('/')[-1]}"
            weight_specs.append({"name": base, "shape": list(arr.shape), "dtype": "float32"})
            weight_arrays.append(arr)
    weights_bin = b"".join(a.tobytes(order="C") for a in weight_arrays)
    with open(os.path.join(output_dir, "group1-shard1of1.bin"), "wb") as f:
        f.write(weights_bin)
    model_json = {
        "format": "layers-model",
        "generatedBy": "keras2-manual-exporter",
        "convertedBy": "isl-fingerspelling-tutor-train_v4.py",
        "modelTopology": model_config,
        "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": weight_specs}],
    }
    with open(os.path.join(output_dir, "model.json"), "w") as f:
        json.dump(model_json, f)


def per_class_report(probs, y, class_names, name):
    preds = probs.argmax(axis=1)
    from collections import Counter
    acc = (preds == y).mean()
    print(f"\n[{name}] acc = {acc:.4f}")
    print(f"{'letter':<8}{'n':<5}{'acc':<8}{'top confusions'}")
    for i, letter in enumerate(class_names):
        mask = y == i
        n = int(mask.sum())
        if n == 0: continue
        a = float((preds[mask] == i).mean())
        wrong = preds[mask][preds[mask] != i]
        if len(wrong) > 0:
            c = Counter(wrong.tolist())
            confusions = ", ".join(f"{class_names[k]}({v})" for k, v in c.most_common(3))
        else:
            confusions = "-"
        print(f"{letter:<8}{n:<5}{a:<8.3f}{confusions}")
    return acc, preds


def main():
    print(f"Loading user data: {USER_CSV}")
    user_df = pd.read_csv(USER_CSV)
    user_feat_cols = [c for c in user_df.columns if c != "label"]
    X_user = user_df[user_feat_cols].to_numpy(dtype=np.float32)
    y_user = user_df["label"].to_numpy()
    print(f"  user samples: {len(X_user)}")

    print(f"Loading + normalizing Kaggle data: {KAGGLE_CSV}")
    X_kag, y_kag = load_kaggle_normalized()
    print(f"  Kaggle samples: {len(X_kag)}")

    encoder = LabelEncoder()
    encoder.fit(sorted(set(y_user) | set(y_kag)))
    class_names = list(encoder.classes_)
    y_user_enc = encoder.transform(y_user)
    y_kag_enc = encoder.transform(y_kag)

    # Hold out BOTH populations' samples for honest validation.
    _, X_user_val, _, y_user_val = train_test_split(
        X_user, y_user_enc, test_size=0.2, stratify=y_user_enc, random_state=RANDOM_SEED
    )
    _, X_kag_val, _, y_kag_val = train_test_split(
        X_kag, y_kag_enc, test_size=0.15, stratify=y_kag_enc, random_state=RANDOM_SEED
    )
    # Rest goes into training
    X_user_train = X_user[X_user.shape[0] - X_user_val.shape[0]:] if False else X_user
    # Above is awkward — rebuild cleanly:
    mask_user_train = np.ones(len(X_user), dtype=bool)
    user_val_idx = set(np.where(
        (X_user[:, None] == X_user_val[None, :]).all(axis=2).any(axis=1)
    )[0].tolist()) if False else None
    # Simpler: redo the split deterministically and reuse
    X_user_train, _, y_user_train, _ = train_test_split(
        X_user, y_user_enc, test_size=0.2, stratify=y_user_enc, random_state=RANDOM_SEED
    )
    X_kag_train, _, y_kag_train, _ = train_test_split(
        X_kag, y_kag_enc, test_size=0.15, stratify=y_kag_enc, random_state=RANDOM_SEED
    )

    # Combine training (Kaggle primary, user as a smaller boost)
    X_train_real = np.concatenate([X_kag_train, X_user_train]).astype(np.float32)
    y_train_real = np.concatenate([y_kag_train, y_user_train])
    print(f"\nTraining mix — Kaggle: {len(X_kag_train)}  User: {len(X_user_train)}  Total: {len(X_train_real)}")

    X_train_aug, y_train_aug = augment_set(X_train_real, y_train_real, n_per=AUG_PER_SAMPLE, seed=RANDOM_SEED)
    print(f"Post-augment — Train: {len(X_train_aug)}")
    print(f"Val sets — User: {len(X_user_val)}  Kaggle: {len(X_kag_val)}")

    shuffle_idx = np.random.default_rng(RANDOM_SEED).permutation(len(X_train_aug))
    X_train_aug = X_train_aug[shuffle_idx]
    y_train_aug = y_train_aug[shuffle_idx]

    model = build_model(num_classes=len(class_names))
    model.summary()

    # Use Kaggle val as the early-stopping signal — it's the bigger,
    # more diverse set and better represents "how does this work for
    # other people" — which is now the actual goal.
    model.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_kag_val, y_kag_val),
        epochs=100,
        batch_size=128,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True)],
        verbose=2,
    )

    print("\n" + "=" * 60)
    print("TWO-POPULATION EVALUATION")
    print("=" * 60)
    probs_user = model.predict(X_user_val, verbose=0)
    probs_kag = model.predict(X_kag_val, verbose=0)
    user_acc, _ = per_class_report(probs_user, y_user_val, class_names, "USER holdout")
    kag_acc, _ = per_class_report(probs_kag, y_kag_val, class_names, "KAGGLE holdout")

    print("\n" + "=" * 60)
    print("STRESS TEST on Kaggle holdout (2x aug, simulates new user)")
    print("=" * 60)
    STRESS_ROT_Z, STRESS_ROT_X, STRESS_ROT_Y = 30.0, 15.0, 15.0
    STRESS_NOISE, STRESS_SCALE = 0.04, 0.15
    rng = np.random.default_rng(99)
    def stress_one(features):
        pts = features.reshape(NUM_LANDMARKS, 3).copy()
        R = (
            rotation_z(rng.uniform(-STRESS_ROT_Z, STRESS_ROT_Z))
            @ rotation_y(rng.uniform(-STRESS_ROT_Y, STRESS_ROT_Y))
            @ rotation_x(rng.uniform(-STRESS_ROT_X, STRESS_ROT_X))
        )
        pts = pts @ R.T
        pts += rng.normal(0.0, STRESS_NOISE, size=pts.shape).astype(np.float32)
        pts *= rng.uniform(1.0 - STRESS_SCALE, 1.0 + STRESS_SCALE)
        return pts.reshape(-1)
    X_kag_stress = np.stack([stress_one(x) for x in X_kag_val])
    probs_ks = model.predict(X_kag_stress, verbose=0)
    preds_ks = probs_ks.argmax(axis=1)
    ks_acc = (preds_ks == y_kag_val).mean()
    print(f"\n[Kaggle clean]  acc = {kag_acc:.4f}")
    print(f"[Kaggle stress] acc = {ks_acc:.4f}")
    top1 = probs_ks.max(axis=1)
    print(f"Mean confidence (stress): {top1.mean():.3f}")
    print(f"Fraction >= 0.75: {(top1 >= 0.75).mean():.3f}")

    export_tfjs_manual(model, OUTPUT_DIR)
    model.save(os.path.join(OUTPUT_DIR, "model.keras"))
    with open(os.path.join(OUTPUT_DIR, "labels.json"), "w") as f:
        json.dump(class_names, f)
    print(f"\nExported TF.js model to {OUTPUT_DIR}/")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  User holdout (clean):  {user_acc:.4f}")
    print(f"  Kaggle holdout (clean): {kag_acc:.4f}")
    print(f"  Kaggle holdout (stress): {ks_acc:.4f}")


if __name__ == "__main__":
    main()
