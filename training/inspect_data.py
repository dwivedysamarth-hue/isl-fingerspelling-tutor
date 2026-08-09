import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

df = pd.read_csv('training/exported_samples.csv')
feature_cols = [c for c in df.columns if c != 'label']
X = df[feature_cols].to_numpy(dtype=np.float32)
y = df['label'].to_numpy()

print('=== Per-row norm (sample energy, low = degenerate/empty) ===')
norms = np.linalg.norm(X, axis=1)
print(f'  min: {norms.min():.3f}  max: {norms.max():.3f}  median: {np.median(norms):.3f}')
print(f'  samples with norm < 1.0: {(norms < 1.0).sum()} / {len(norms)}')

zero_heavy = (np.abs(X) < 0.001).sum(axis=1)
print(f'  samples with >40 of 63 features near zero: {(zero_heavy > 40).sum()}')

print('\n=== Q class (highest variance) ===')
q = X[y == 'Q']
print(f'  Q intra mean dist: {pdist(q).mean():.3f}, max: {pdist(q).max():.3f}')

print('\n=== Are any classes basically the same hand signed 30 times? ===')
for letter in ['V', 'I', 'M', 'U', 'D', 'B', 'S', 'K']:
    cls = X[y == letter]
    centroid = cls.mean(axis=0)
    d = np.linalg.norm(cls - centroid, axis=1)
    print(f'  {letter}: median-to-centroid = {np.median(d):.3f}, max = {d.max():.3f}')

print('\n=== Top 10 closest centroid pairs (likely confusion candidates) ===')
from itertools import combinations
centroids = {l: X[y == l].mean(axis=0) for l in sorted(set(y))}
pairs = []
for a, b in combinations(sorted(centroids.keys()), 2):
    d = np.linalg.norm(centroids[a] - centroids[b])
    pairs.append((d, a, b))
pairs.sort()
for d, a, b in pairs[:10]:
    print(f'  {a}-{b}: {d:.3f}')
