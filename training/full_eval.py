"""Stress test v4 on user holdout too, since the v4 model now
primarily serves multi-person generalization but we still want
to confirm the dev's hand works."""
import os
import sys
import numpy as np
import pandas as pd
import tf_keras as keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

USER_CSV = "training/exported_samples.csv"
MODEL_PATH = "public/models/classifier/model.keras"
FEATURE_COUNT = 63
NUM_LANDMARKS = 21
RANDOM_SEED = 42

STRESS_ROT_Z, STRESS_ROT_X, STRESS_ROT_Y = 30.0, 15.0, 15.0
STRESS_NOISE, STRESS_SCALE = 0.04, 0.15

def rotation_x(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
def rotation_y(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
def rotation_z(deg):
    r = np.deg2rad(deg); c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

def stress_one(features, rng):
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

# Load data + model
df = pd.read_csv(USER_CSV)
feat_cols = [c for c in df.columns if c != "label"]
X = df[feat_cols].to_numpy(dtype=np.float32)
y_raw = df["label"].to_numpy()
encoder = LabelEncoder()
encoder.fit(sorted(set(y_raw)))
y = encoder.transform(y_raw)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)

model = keras.models.load_model(MODEL_PATH, compile=False)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# User clean
probs = model.predict(X_val, verbose=0)
preds = probs.argmax(axis=1)
print(f"\n[USER clean] acc = {(preds == y_val).mean():.4f}")

# User stress
rng = np.random.default_rng(99)
X_stress = np.stack([stress_one(x, rng) for x in X_val])
probs_s = model.predict(X_stress, verbose=0)
preds_s = probs_s.argmax(axis=1)
print(f"[USER stress] acc = {(preds_s == y_val).mean():.4f}")
top1 = probs_s.max(axis=1)
print(f"Mean conf (stress): {top1.mean():.3f}")
print(f"Fraction >= 0.75: {(top1 >= 0.75).mean():.3f}")

from collections import Counter
print("\nPer-class user stress:")
class_names = list(encoder.classes_)
print(f"{'letter':<8}{'n':<5}{'acc':<8}{'confusions'}")
for i, name in enumerate(class_names):
    mask = y_val == i
    n = int(mask.sum())
    if n == 0: continue
    a = float((preds_s[mask] == i).mean())
    wrong = preds_s[mask][preds_s[mask] != i]
    if len(wrong) > 0:
        c = Counter(wrong.tolist())
        confusions = ", ".join(f"{class_names[k]}({v})" for k, v in c.most_common(3))
    else:
        confusions = "-"
    print(f"{name:<8}{n:<5}{a:<8.3f}{confusions}")
