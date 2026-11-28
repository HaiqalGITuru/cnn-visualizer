"""Train ShapeCNN on the Quick, Draw! data (from download_quickdraw.py) plus synthetic data.

    python train.py                 # 10 epochs
    python train.py --epochs 15

Data split: 90% train, 10% test (the test split is also used for the automatic demo on the big screen).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset import DERIVED, load_class
from model import CLASSES, SYNTHETIC, ShapeCNN
from prep import normalize_bitmap_28

BASE = Path(__file__).parent
DATA = BASE / "data" / "quickdraw"
CACHE = BASE / "data" / "prepared.npz"


def prepare(per_class: int):
    """Normalize every bitmap to 32x32 (once, then cached in data/prepared.npz).
    R marks REAL drawings (True) vs synthetic ones (False)."""
    if CACHE.exists():
        z = np.load(CACHE)
        if "R" in z and z["per_class"] == per_class and list(z["names"]) == [c[0] for c in CLASSES]:
            return z["X"], z["Y"], z["R"]
    xs, ys, rs = [], [], []
    for k, (name, label) in enumerate(CLASSES):
        raw, real = load_class(name, per_class)
        t0 = time.time()
        xs.append(np.stack([normalize_bitmap_28(r) for r in raw]).astype(np.float16))
        ys.append(np.full(len(raw), k, np.int64))
        rs.append(real)
        origin = "real" if real.all() else "synthetic" if not real.any() else f"{real.sum()} real + {(~real).sum()} synthetic"
        print(f"  {label:18s} {len(raw):6d} drawings ({origin}, {time.time() - t0:.0f} s)")
    X, Y, R = np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)
    np.savez_compressed(CACHE, X=X, Y=Y, R=R, per_class=per_class, names=[c[0] for c in CLASSES])
    return X, Y, R


def split(X, Y, test_frac=0.1, seed=0):
    """Test split = the LAST 10% of each class (the same every time; also used by the server's demo)."""
    tr, te = [], []
    for k in range(len(CLASSES)):
        idx = np.nonzero(Y == k)[0]
        n_te = int(len(idx) * test_frac)
        tr.append(idx[:-n_te]); te.append(idx[-n_te:])
    return np.concatenate(tr), np.concatenate(te)


def augment(x):
    """Augmentation that is SAFE for shapes: only small rotations (a square rotated 45° is a rhombus!),
    shift, scale, slight shear, and thicker/thinner strokes."""
    b = x.shape[0]
    ang = (torch.rand(b) - 0.5) * 2 * np.radians(12)
    sc = 1 + (torch.rand(b) - 0.5) * 0.25
    sh = (torch.rand(b) - 0.5) * 0.2
    tx, ty = [(torch.rand(b) - 0.5) * 0.15 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    r = torch.rand(b, 1, 1, 1)
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = 0.5 * (x - F.max_pool2d(-x, 3, 1, 1))
    return torch.where(r < 0.25, thick, torch.where(r < 0.45, thin, x))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ok = n = 0
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for x, y in loader:
        p = model(x.float()).argmax(1)
        ok += (p == y).sum().item(); n += len(y)
        np.add.at(conf, (y.numpy(), p.numpy()), 1)
    return ok / n, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--per-class", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    torch.manual_seed(0)

    print("Preparing data...")
    X, Y, R = prepare(args.per_class)
    tr, te = split(X, Y)
    Xt = torch.from_numpy(X)[:, None]
    Yt = torch.from_numpy(Y)
    train_dl = DataLoader(TensorDataset(Xt[tr], Yt[tr]), batch_size=args.batch, shuffle=True)
    test_dl = DataLoader(TensorDataset(Xt[te], Yt[te]), batch_size=1024)
    print(f"{len(tr)} train, {len(te)} test, {len(CLASSES)} classes")

    model = ShapeCNN()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        total, t0 = 0.0, time.time()
        for x, y in train_dl:
            loss = loss_fn(model(augment(x.float())), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            total += loss.item()
        acc, conf = evaluate(model, test_dl)
        print(f"Epoch {ep:2d}/{args.epochs}  loss {total / len(train_dl):.4f}  test accuracy {acc * 100:.2f}%"
              f"  ({time.time() - t0:.0f} s)")
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "acc": acc,
                        "per_class": args.per_class}, BASE / "model.pt")

    print(f"\nDone. Best accuracy {best * 100:.2f}% -> model.pt")
    # re-evaluate the BEST model, separately for real and synthetic drawings
    model.load_state_dict(torch.load(BASE / "model.pt", map_location="cpu")["state_dict"])
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x.float()).argmax(1) for x, _ in test_dl]).numpy()
    y, r = Y[te], R[te]
    n = len(CLASSES)
    conf = np.zeros((n, n), int)
    np.add.at(conf, (y, pred), 1)
    pure = [k for k, (nm, _) in enumerate(CLASSES) if nm in SYNTHETIC and nm not in DERIVED]
    print(f"Accuracy on REAL drawings only    : {(pred[r] == y[r]).mean() * 100:.2f}%  ({r.sum()} drawings)")
    print(f"Accuracy on synthetic drawings only: {(pred[~r] == y[~r]).mean() * 100:.2f}%  ({(~r).sum()} drawings)")
    print(f"REAL drawings misread as a purely synthetic shape: {np.isin(pred[r], pure).mean() * 100:.2f}%")
    print("  (synthetic scores tend to be too high: the honest test is drawing on the tablet yourself)")

    print("\nPer-class accuracy (real / synthetic) and most common confusion:")
    for k, (name, label) in enumerate(CLASSES):
        row = conf[k].copy()
        a = row[k] / max(row.sum(), 1)
        parts = []
        for flag, kind in ((True, "real"), (False, "synthetic")):
            m = (y == k) & (r == flag)
            if m.any():
                parts.append(f"{kind} {(pred[m] == k).mean() * 100:5.1f}% ({m.sum()})")
        row[k] = -1
        j = int(row.argmax())
        print(f"  {label:18s} {a * 100:5.1f}%   [{', '.join(parts)}]   -> {CLASSES[j][1]} ({conf[k][j]})")


if __name__ == "__main__":
    main()
