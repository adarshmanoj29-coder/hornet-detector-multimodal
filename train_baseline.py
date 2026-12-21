"""Baseline hornet detector: logistic regression on the spectrum of each 1-second clip.

Two tests:
  random split: clips from the same recording can be in both training and test (too easy)
  month split:  train on two months, test on the third (the honest one)
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio import load_clip, read_labels, spectrogram

labels = read_labels()
X = []
for rec, time_s, _ in labels:
    _, _, db = spectrogram(load_clip(rec, time_s))
    X.append(np.concatenate([db.mean(axis=1), db.std(axis=1)]))   # average level and its variation
X = np.array(X)
name = np.array([label for _, _, label in labels])
y = (name == "hornet").astype(int)
month = np.array([rec.split("_")[0] for rec, _, _ in labels])


def run(splits):
    """Every clip is predicted once, by a model that did not train on it."""
    pred = np.zeros(len(y), dtype=int)
    for train, test in splits:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    return pred


def report(title, pred, mask=None):
    mask = np.ones(len(y), dtype=bool) if mask is None else mask
    out = {}
    text = []
    for label in ("hornet", "bee", "background"):
        m = mask & (name == label)
        if m.any():
            hits, total = int(pred[m].sum()), int(m.sum())
            out[label] = [hits, total]
            text.append(f"{label} {hits}/{total} ({hits / total:.0%})")
    print(f"{title:<14s} called hornet: " + " | ".join(text))
    return out


results = {}
pred = run(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
results["random"] = report("RANDOM SPLIT", pred)
print()
pred = run(LeaveOneGroupOut().split(X, y, month))
results["month"] = report("MONTH SPLIT", pred)
for m in ("oct", "dec", "may"):
    results[f"month_{m}"] = report(f"  test on {m}", pred, month == m)

os.makedirs("results", exist_ok=True)
with open("results/baseline.json", "w") as fh:
    json.dump(results, fh, indent=2)
print("\nSaved results/baseline.json")