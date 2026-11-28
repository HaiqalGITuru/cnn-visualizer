"""Builds the data for each class: real Quick, Draw! drawings, synthetic drawings, or a mix of both.

Some Quick, Draw! categories turn out to contain more than one shape:
  - "square"   : some are really RECTANGLES                 -> moved to the rectangle class
  - "triangle" : some are drawn as RIGHT triangles          -> moved to the right-triangle class
  - "diamond"  : mostly GEMS (diamond gemstones), some RHOMBUSES -> split apart

The split uses simple geometric rules on the 28x28 bitmaps (see the functions below).
Ambiguous drawings (between two shapes) are dropped, so every class keeps clean labels.
Mixed classes (rectangle, right triangle, rhombus) get the real drawings that were split out,
topped up with synthetic drawings until there are enough.

    python dataset.py --preview     # save a sample sheet of the split to data/split_preview.png
"""
import zlib
from pathlib import Path

import numpy as np

from model import CLASSES, SYNTHETIC

DATA = Path(__file__).parent / "data" / "quickdraw"

# Split functions return 1 = goes to the target class, 0 = stays in the source class,
# -1 = ambiguous (dropped from both). The mapping (DERIVED) is defined below the functions.


def _main_run(mask_1d, weight):
    """The contiguous run (no gaps) with the most ink. Small marks separated by a gap
    (dots, writing, a second drawing) are left out."""
    runs, start = [], None
    for i, m in enumerate(list(mask_1d) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((weight[start:i].sum(), start, i - 1))
            start = None
    return max(runs)[1:] if runs else None


def _bbox(img):
    """Bounding box of the main shape (separate marks are ignored)."""
    ink = img > 60
    if ink.sum() < 20:
        return None
    ry = _main_run(ink.any(1), ink.sum(1))
    rx = _main_run(ink.any(0), ink.sum(0))
    y0, y1 = ry
    x0, x1 = rx
    if min(y1 - y0, x1 - x0) < 5:   # straight line / dot: not a shape
        return None
    return y0, y1, x0, x1


def _edge_cover(img, band=2):
    """How fully each side of the bounding box is covered by ink: (top, bottom, left, right), 0..1."""
    b = _bbox(img)
    if b is None:
        return None
    y0, y1, x0, x1 = b
    ink = img > 60
    top = ink[y0:y0 + band + 1, x0:x1 + 1].any(0).mean()
    bot = ink[y1 - band:y1 + 1, x0:x1 + 1].any(0).mean()
    left = ink[y0:y1 + 1, x0:x0 + band + 1].any(1).mean()
    right = ink[y0:y1 + 1, x1 - band:x1 + 1].any(1).mean()
    return top, bot, left, right


def split_rectangle(img):
    b = _bbox(img)
    if b is None:
        return -1
    h, w = b[1] - b[0] + 1, b[3] - b[2] + 1
    r = max(h, w) / min(h, w)
    if r < 1.25:
        return 0
    # a real rectangle: all four sides fully cover the bounding box edges
    # (rejects a square + a mark beside it that stretches the box)
    return 1 if r >= 1.45 and min(_edge_cover(img)) >= 0.75 else -1


def split_right_triangle(img):
    """An upright right triangle fully covers two ADJACENT sides of the bounding box with ink
    (its two legs). An isosceles triangle only covers one side (its base)."""
    c = _edge_cover(img)
    if c is None:
        return -1
    top, bot, left, right = c
    y0, y1, x0, x1 = _bbox(img)
    if min(y1 - y0, x1 - x0) < 10:   # very thin triangle: its short side is always "covered", cannot be judged
        return -1
    # (leg 1, leg 2, the two opposite sides) for every possible right-angle corner
    corners = [(top, left, bot, right), (top, right, bot, left), (bot, left, top, right), (bot, right, top, left)]
    best = max(min(a, b) for a, b, _, _ in corners)
    if best < 0.6:
        return 0
    # the sides opposite the right angle are only touched at their ends (not a box / full scribble)
    ok = any(min(a, b) >= 0.8 and max(c2, d2) < 0.45 for a, b, c2, d2 in corners)
    return 1 if ok else -1


def split_rhombus(img):
    """A rhombus standing on a corner: no bounding-box side is covered by ink, and its topmost/bottom/left/right
    points sit near the MIDDLE of each side. A gem (diamond) has a flat top instead."""
    c = _edge_cover(img, band=1)
    if c is None:
        return -1
    y0, y1, x0, x1 = _bbox(img)
    ink = img > 60
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0 + 1, y1 - y0 + 1
    # ink position in the top/bottom row and left/right column, relative to the center
    row = lambda a: np.nonzero(a)[0].mean() if a.any() else 1e9
    off = [abs(row(ink[y0]) - cx) / w, abs(row(ink[y1]) - cx) / w,
           abs(row(ink[:, x0]) - cy) / h, abs(row(ink[:, x1]) - cy) / h]
    if max(c) < 0.4 and max(off) < 0.15:
        return 1
    if c[0] > 0.5:   # flat top = gem
        return 0
    return -1


DERIVED = {
    "rectangle": ("square", split_rectangle),
    "right_triangle": ("triangle", split_right_triangle),
    "rhombus": ("diamond", split_rhombus),
}
SOURCES = {src: (dst, fn) for dst, (src, fn) in DERIVED.items()}


def _split_labels(src):
    """Split result for a whole source file (cached, because several classes use it)."""
    cache = DATA / f"{src}.split.npy"
    raw = np.load(DATA / f"{src}.npy", mmap_mode="r")
    if cache.exists():
        lab = np.load(cache)
        if len(lab) == len(raw):
            return raw, lab
    fn = SOURCES[src][1]
    lab = np.array([fn(r.reshape(28, 28)) for r in raw], np.int8)
    np.save(cache, lab)
    return raw, lab


def _synthetic(name, n):
    path = DATA / f"{name}.npy"
    if path.exists() and len(np.load(path, mmap_mode="r")) >= n:
        return np.load(path, mmap_mode="r")[:n]
    import gen_synthetic
    print(f"  generating synthetic data for {name} ({n} drawings) ...")
    DATA.mkdir(parents=True, exist_ok=True)
    arr = gen_synthetic.generate(name, n)
    np.save(path, arr)
    return arr


def load_class(name, n):
    """-> (bitmaps uint8 [N, 784], is_real bool [N]). Shuffled in a fixed order (the same every time),
    so the last 10% (the test split) fairly mixes real and synthetic drawings."""
    if name in SOURCES:                        # source class: drop moved / ambiguous drawings
        raw, lab = _split_labels(name)
        x = np.asarray(raw[lab == 0][:n])
        real = np.ones(len(x), bool)
    elif name in DERIVED:                      # mixed class
        raw, lab = _split_labels(DERIVED[name][0])
        xr = np.asarray(raw[lab == 1][:n])
        xs = np.asarray(_synthetic(name, max(0, n - len(xr))))
        x = np.concatenate([xr, xs]) if len(xs) else xr
        real = np.r_[np.ones(len(xr), bool), np.zeros(len(xs), bool)]
    elif name in SYNTHETIC:
        x = np.asarray(_synthetic(name, n))
        real = np.zeros(len(x), bool)
    else:
        path = DATA / f"{name}.npy"
        if not path.exists():
            raise SystemExit(f"{path} not found. Run first:  python download_quickdraw.py")
        x = np.asarray(np.load(path, mmap_mode="r")[:n])
        real = np.ones(len(x), bool)
    order = np.random.RandomState(zlib.crc32(name.encode())).permutation(len(x))
    return x[order], real[order]


def main():
    import argparse
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    rows = []
    for src, (dst, _) in SOURCES.items():
        raw, lab = _split_labels(src)
        print(f"  {src:9s}: kept {np.mean(lab == 0) * 100:4.1f}%  -> {dst} {np.mean(lab == 1) * 100:4.1f}%"
              f"  dropped {np.mean(lab == -1) * 100:4.1f}%")
        if args.preview:
            for v in (0, 1, -1):
                idx = np.nonzero(lab == v)[0][:16]
                tiles = [raw[i].reshape(28, 28) for i in idx] + [np.zeros((28, 28), np.uint8)] * (16 - len(idx))
                rows.append(np.concatenate([np.pad(255 - t, 1, constant_values=180) for t in tiles], 1))
    if args.preview:
        out = DATA.parent / "split_preview.png"
        sheet = np.concatenate(rows, 0)
        Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3), Image.NEAREST).save(out)
        print(f"Sample sheet (per source: rows kept / moved / dropped): {out}")


if __name__ == "__main__":
    main()
