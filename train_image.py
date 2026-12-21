"""Fine-tune a small pretrained network on photos: Asian hornet, European hornet, wasp."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = "data/images/data3000/data"
CLASSES = ["Vespa_velutina", "Vespa_crabro", "Vespula_sp"]
SHORT = ["Asian hornet", "European hornet", "wasp"]
SIZE, CROP = 240, 224
EPOCHS, BATCH, LR = 6, 32, 5e-4
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # what the pretrained network expects
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_split(split):
    """All photos as 240 x 240 uint8. Cached, because opening big photos is slow."""
    cache = f"data/images/{split}_{SIZE}.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"]
    X, y, skipped = [], [], 0
    for c, folder in enumerate(CLASSES):
        path = f"{ROOT}/{split}/images/{folder}"
        for file in sorted(os.listdir(path)):
            try:
                with Image.open(f"{path}/{file}") as im:
                    im = ImageOps.exif_transpose(im).convert("RGB").resize((SIZE, SIZE))
                X.append(np.asarray(im))
                y.append(c)
            except OSError:
                skipped += 1
        print(f"  {split} {folder}: done")
    print(f"  skipped {skipped} unreadable files")
    X, y = np.stack(X), np.array(y)
    np.savez(cache, X=X, y=y)
    return X, y


def fingerprint(x):
    """64-bit pattern of a photo. Copies of the same photo get almost the same bits."""
    small = np.asarray(Image.fromarray(x).convert("L").resize((9, 8)), dtype=int)
    return (small[:, 1:] > small[:, :-1]).ravel()


def drop_copies(X, y, X_test):
    """Remove training photos that are nearly identical to a test photo."""
    test = np.array([fingerprint(x) for x in X_test])
    keep = np.array([(fingerprint(x) != test).sum(axis=1).min() > 4 for x in X])
    print(f"Removed {int((~keep).sum())} training photos that also appear in the test set")
    return X[keep], y[keep]


def to_tensor(x):
    return (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def train_batch(x, rng):
    """Random crop, mirror and brightness, so the network sees each photo differently."""
    i, j = rng.integers(0, SIZE - CROP + 1, 2)
    x = x[:, i:i + CROP, j:j + CROP]
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    x = np.clip(x * rng.uniform(0.7, 1.3), 0, 255).astype(np.uint8)
    return to_tensor(x)


def predict(model, X):
    model.eval()
    m = (SIZE - CROP) // 2
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = to_tensor(X[i:i + 64, m:m + CROP, m:m + CROP])
            out.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(out)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    print("Loading photos (slow only the first time)...")
    X, y = load_split("train")
    X_test, y_test = load_split("val")
    X, y = drop_copies(X, y, X_test)
    print(f"Training photos: {len(X)}, test photos: {len(X_test)}")

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.momentum = 0.1       # adapt faster to our photos (default here is 0.01)
    steps = EPOCHS * (len(X) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order, total = rng.permutation(len(X)), 0.0
        for b in range(len(X) // BATCH):
            idx = order[b * BATCH:(b + 1) * BATCH]
            loss = loss_fn(model(train_batch(X[idx], rng)), torch.from_numpy(y[idx]).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch}/{EPOCHS}  loss {total / (len(X) // BATCH):.3f}  ({time.time() - start:.0f} s)")

    prob = predict(model, X_test)      # the test photos are used only here, after training
    pred = prob.argmax(1)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y_test, pred), 1)
    acc = float((pred == y_test).mean())
    print(f"\nTest accuracy: {acc:.1%}")
    print("Rows = true, columns = predicted")
    print(" " * 16 + "".join(f"{s:>16s}" for s in SHORT))
    for s, row in zip(SHORT, cm):
        print(f"{s:<16s}" + "".join(f"{v:>16d}" for v in row))
    others = cm[1:].sum()
    print(f"\nAsian hornets found: {cm[0, 0]}/{cm[0].sum()} ({cm[0, 0] / cm[0].sum():.0%})")
    print(f"False alarms: {cm[1:, 0].sum()}/{others} ({cm[1:, 0].sum() / others:.0%})")

    for d in ("models", "results", "docs"):
        os.makedirs(d, exist_ok=True)
    torch.save(model.state_dict(), "models/image.pt")
    np.savez("models/image_test.npz", prob=prob, y=y_test)
    with open("results/image.json", "w") as fh:
        json.dump({"accuracy": acc, "confusion": cm.tolist(), "classes": SHORT}, fh, indent=2)

    wrong = np.where(pred != y_test)[0][:12]
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(X_test[i])
        ax.set_title(f"true: {SHORT[y_test[i]]}\nsaid: {SHORT[pred[i]]}", fontsize=9)
    fig.tight_layout()
    fig.savefig("docs/image_mistakes.png", dpi=110)
    print("Saved models/image.pt, results/image.json, docs/image_mistakes.png")


if __name__ == "__main__":
    main()