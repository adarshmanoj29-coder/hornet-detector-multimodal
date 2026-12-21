"""Which features still work on a month the model has never heard?

raw:      average spectrum of the clip (also contains the microphone and the place)
peaks:    same spectrum minus its smooth shape, so only narrow lines such as wingbeats stay
wingbeat: 2 numbers, strength of a hornet hum (95-135 Hz) and of a bee hum (190-260 Hz)
"""
import json
import os

import numpy as np
from scipy.ndimage import median_filter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio import load_clip, read_labels, spectrogram

labels = read_labels()
spectra = []
for rec, time_s, _ in labels:
    f, _, db = spectrogram(load_clip(rec, time_s))
    spectra.append(db.mean(axis=1))
raw = np.array(spectra)
peaks = raw - median_filter(raw, size=(1, 21), mode="nearest")   # 21 bins = about 160 Hz


def hum_strength(curve, low, high, harmonics):
    """Best average peak height over all wingbeat pitches from low to high Hz."""
    pitches = np.arange(low, high + 1, 2.0)
    return np.mean([np.interp(h * pitches, f, curve) for h in harmonics], axis=0).max()


# A bee line at 220 Hz can look like the 2nd harmonic of a 110 Hz hornet.
# Harmonics 1 and 3 of the hornet have no bee line, so only those are used.
wingbeat = np.array([[hum_strength(c, 95, 135, (1, 3)), hum_strength(c, 190, 260, (1, 2))]
                     for c in peaks])

name = np.array([label for _, _, label in labels])
y = (name == "hornet").astype(int)
month = np.array([rec.split("_")[0] for rec, _, _ in labels])

results = {}
for title, X, C in [("raw", raw, 0.01), ("peaks", peaks, 0.01), ("wingbeat", wingbeat, 1.0)]:
    pred = np.zeros(len(y), dtype=int)
    for train, test in LeaveOneGroupOut().split(X, y, month):
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    print(f"\n{title.upper()} (tested on unseen months), called hornet:")
    results[title] = {}
    for m in ("all", "oct", "dec", "may"):
        text = []
        for label in ("hornet", "bee", "background"):
            sel = (name == label) & ((month == m) | (m == "all"))
            if sel.any():
                hits, total = int(pred[sel].sum()), int(sel.sum())
                results[title][f"{m}_{label}"] = [hits, total]
                text.append(f"{label} {hits}/{total} ({hits / total:.0%})")
        print(f"  {m:<4s}" + " | ".join(text))

print("\nMedian strength in dB (hornet hum, bee hum):")
for m in ("oct", "dec", "may"):
    for label in ("hornet", "bee", "background"):
        sel = (name == label) & (month == m)
        if sel.any():
            a, b = np.median(wingbeat[sel], axis=0)
            print(f"  {m} {label:<11s} {a:5.1f} {b:5.1f}")

os.makedirs("results", exist_ok=True)
with open("results/features.json", "w") as fh:
    json.dump(results, fh, indent=2)
print("\nSaved results/features.json")