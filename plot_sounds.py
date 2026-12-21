"""Compare hornet, bee and background: one example each, and the class averages."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audio import load_clip, open_recording, read_labels, spectrogram

labels = read_labels()
for name in sorted({rec for rec, _, _ in labels}):
    sr, x = open_recording(name)
    print(f"{name}: {sr} Hz, {len(x) / sr:.0f} s, shape {x.shape}, {x.dtype}")

fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
examples = [("oct_2", 5, "hornet"), ("may_1", 131, "bee"), ("dec_1", 225, "background")]
for ax, (rec, time_s, label) in zip(axes, examples):
    f, t, db = spectrogram(load_clip(rec, time_s))
    ax.pcolormesh(t, f, db, cmap="magma", vmin=-20, vmax=30, shading="auto")
    ax.set(title=f"{label} ({rec}, {time_s} s)", xlabel="Time (s)", ylabel="Frequency (Hz)")

for label, colour in [("hornet", "tab:red"), ("bee", "tab:orange"), ("background", "tab:gray")]:
    curves = []
    for rec, time_s, lab in labels:
        if lab == label:
            f, _, db = spectrogram(load_clip(rec, time_s))
            curves.append(db.mean(axis=1))
    mean = np.mean(curves, axis=0)
    axes[3].plot(f, mean, color=colour, label=f"{label} (n={len(curves)})")
    low = (f >= 80) & (f <= 300)
    print(f"{label}: strongest average frequency between 80 and 300 Hz = {f[low][mean[low].argmax()]:.0f} Hz")
axes[3].set(title="Average of all clips", xlabel="Frequency (Hz)", ylabel="Relative level (dB)", xlim=(60, 800))
axes[3].legend()

os.makedirs("docs", exist_ok=True)
fig.tight_layout()
fig.savefig("docs/sounds.png", dpi=130)
print("Saved docs/sounds.png")