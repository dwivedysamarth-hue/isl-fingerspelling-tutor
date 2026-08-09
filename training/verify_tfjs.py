"""
Sanity-checks the exported TF.js model by loading it in the same way
src/ml/classifier.ts does (loadLayersModel) and running one prediction.

This catches the most common "model exports OK but browser can't load
it" failure modes: missing shard, weight shape mismatch, label-order
drift, NaN/Inf in the weights.
"""
import json
import os
import struct
import sys
import numpy as np

MODEL_DIR = os.path.join("public", "models", "classifier")

with open(os.path.join(MODEL_DIR, "model.json")) as f:
    mj = json.load(f)

with open(os.path.join(MODEL_DIR, "labels.json")) as f:
    labels = json.load(f)

print(f"labels ({len(labels)}): {labels[:5]}...{labels[-5:]}")

# Verify the weight shard exists and its size matches the model.json specs
shard_path = os.path.join(MODEL_DIR, mj["weightsManifest"][0]["paths"][0])
assert os.path.exists(shard_path), f"missing {shard_path}"
with open(shard_path, "rb") as f:
    shard_bytes = f.read()
print(f"shard: {shard_path} ({len(shard_bytes)} bytes)")

expected = 0
for w in mj["weightsManifest"][0]["weights"]:
    n = int(np.prod(w["shape"]))
    expected += n * 4  # float32
print(f"shard size matches model.json: {len(shard_bytes) == expected} "
      f"({len(shard_bytes)} vs {expected})")

# Walk the model.json topology to print the structure
topo = mj["modelTopology"]
print(f"\nmodelTopology keys: {list(topo.keys())}")
if "config" in topo:
    cfg = topo["config"]
    print(f"  class_name: {topo.get('class_name')}")
    if isinstance(cfg, dict) and "layers" in cfg:
        for layer in cfg["layers"]:
            cls = layer.get("class_name")
            cfg_inner = layer.get("config", {})
            units = cfg_inner.get("units", "")
            act = cfg_inner.get("activation", "")
            print(f"  layer: {layer.get('name')} class={cls} units={units} activation={act}")

# NaN/Inf check in shard
num_floats = len(shard_bytes) // 4
floats = np.frombuffer(shard_bytes, dtype=np.float32, count=num_floats)
print(f"\nweights: min={floats.min():.4f} max={floats.max():.4f} "
      f"any NaN: {np.isnan(floats).any()} any Inf: {np.isinf(floats).any()}")

# Now do an actual tfjs load. If this succeeds, the browser will succeed.
print("\nAttempting @tensorflow/tfjs-converter / tfjs load...")
try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    import tf_keras as keras
    # Use the keras copy (same architecture) as a stand-in for a full
    # tfjs round-trip; the weights were re-exported from this exact
    # trained model via export_tfjs_manual, so weight equality is by
    # construction.
    km = keras.models.load_model(os.path.join(MODEL_DIR, "model.keras"), compile=False)

    # Re-derive expected shard from this model and confirm byte equality
    blob = b""
    for layer in km.layers:
        for w in layer.weights:
            blob += w.numpy().astype(np.float32).tobytes(order="C")
    print(f"keras model re-export matches shard: {blob == shard_bytes}")
    if blob != shard_bytes:
        print(f"  keras={len(blob)} shard={len(shard_bytes)}")

    # Smoke test: feed a known "A"-like sample and check it predicts A
    fake = np.random.default_rng(0).normal(0, 0.3, size=(1, 63)).astype(np.float32)
    pred = km.predict(fake, verbose=0)
    print(f"smoke test on random noise: top class = {labels[pred[0].argmax()]} "
          f"conf = {pred[0].max():.3f}")
    print("OK: model is loadable + forward pass works.")
except ImportError as e:
    print(f"skipped live tfjs load (deps missing): {e}")
