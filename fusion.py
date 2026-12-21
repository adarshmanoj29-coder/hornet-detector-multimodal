"""Combine sound and image. Does using both beat using one, also when a sensor is bad?

The photos and sounds come from different sources, so the pairs are SIMULATED:
  Asian hornet photo    + Asian hornet sound
  wasp photo            + bee or background sound
  European hornet photo + Asian hornet sound (worst case: we have no European hornet
                          sound, so we assume the microphone cannot tell them apart)
Every photo is paired with every matching sound.
"""
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import mobilenet_v3_small

from audio import SR, load_clip, read_labels, spectrogram
from train_image import load_split, predict

rng = np.random.default_rng(0)
HIGHPASS = butter(4, 60, "highpass", fs=SR, output="sos")


def wingbeat(clip):
    """Strength of a hornet hum and of a bee hum, as in compare_features.py."""
    f, _, db = spectrogram(clip)
    curve = db.mean(axis=1)
    curve = curve - median_filter(curve, size=21, mode="nearest")
    out = []
    for low, high, harmonics in [(95, 135, (1, 3)), (190, 260, (1, 2))]:
        pitches = np.arange(low, high + 1, 2.0)
        out.append(np.mean([np.interp(h * pitches, f, curve) for h in harmonics], axis=0).max())
    return out


def add_noise(clip, times=3.0):
    """Hiss that is 3 times as strong as the clip itself (without rumble below 60 Hz)."""
    level = sosfilt(HIGHPASS, clip).std()
    return clip + rng.standard_normal(len(clip)) * level * times


def bad_camera(x):
    """Dark and very blurry photo: reduced to 32 x 32 pixels, 40% brightness."""
    small = Image.fromarray(x).resize((32, 32)).resize((x.shape[1], x.shape[0]))
    return (np.asarray(small) * 0.4).astype(np.uint8)


# Sound: every clip is scored by a model that never heard its month
labels = read_labels()
clips = [load_clip(rec, t) for rec, t, _ in labels]
name = np.array([label for _, _, label in labels])
month = np.array([rec.split("_")[0] for rec, _, _ in labels])
good = np.array([wingbeat(c) for c in clips])
noisy = np.array([wingbeat(add_noise(c)) for c in clips])
sound = {"good": np.zeros(len(name)), "bad": np.zeros(len(name))}
for train, test in LeaveOneGroupOut().split(good, name, month):
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    model.fit(good[train], name[train] == "hornet")
    sound["good"][test] = model.predict_proba(good[test])[:, 1]
    sound["bad"][test] = model.predict_proba(noisy[test])[:, 1]

# Image: probability of "Asian hornet" for the 297 test photos
net = mobilenet_v3_small(weights=None)
net.classifier[3] = nn.Linear(net.classifier[3].in_features, 3)
net.load_state_dict(torch.load("models/image.pt"))
X, y = load_split("val")
image = {"good": predict(net, X)[:, 0],
         "bad": predict(net, np.stack([bad_camera(x) for x in X]))[:, 0]}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def score(photo, snd, how):
    """Share of all photo-sound pairs that are called Asian hornet."""
    a, b = logit(photo)[:, None], logit(snd)[None, :]
    grid = {"sound": a * 0 + b, "image": a + b * 0, "both": (a + b) / 2, "agree": np.minimum(a, b)}[how]
    return float((grid > 0).mean())


results = {}
print("Share of pairs called Asian hornet. First column should be high, the others low.\n")
for title, cam, mic in [("Both sensors good", "good", "good"), ("Bad camera", "bad", "good"),
                        ("Noisy microphone", "good", "bad"), ("Both bad", "bad", "bad")]:
    print(f"{title}\n{'':8s}{'Asian hornet':>14s}{'European hornet':>18s}{'wasp/bee':>10s}{'average score':>16s}")
    for how in ("sound", "image", "both", "agree"):
        p, s = image[cam], sound[mic]
        hit = score(p[y == 0], s[name == "hornet"], how)
        euro = score(p[y == 1], s[name == "hornet"], how)
        other = score(p[y == 2], s[name != "hornet"], how)
        average = (hit + 1 - (euro + other) / 2) / 2
        results[f"{title} | {how}"] = [round(v, 4) for v in (hit, euro, other, average)]
        print(f"{how:8s}{hit:>14.1%}{euro:>18.1%}{other:>10.1%}{average:>16.1%}")
    print()

os.makedirs("results", exist_ok=True)
with open("results/fusion.json", "w") as fh:
    json.dump(results, fh, indent=2)
print("Saved results/fusion.json")