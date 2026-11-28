"""Normalize drawings to 32x32 — used IDENTICALLY for the training data (Quick, Draw!) and tablet drawings.

The key to real-world accuracy: the model only works well when tablet drawings are processed exactly like
its training data. So both go through: crop to the bounding box -> pad to a square (aspect ratio kept) ->
shrink to 24x24 -> place in the center of a 32x32 canvas (4-pixel margin).
"""
import numpy as np
from PIL import Image, ImageDraw

SIZE, INNER = 32, 24


def normalize(img: np.ndarray) -> np.ndarray:
    """img: 2D float array 0..1 (bright strokes on a dark background) -> 32x32 float array 0..1."""
    ys, xs = np.nonzero(img > 0.1)
    if len(xs) == 0:
        return np.zeros((SIZE, SIZE), np.float32)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop
    im = Image.fromarray((sq * 255).astype(np.uint8)).resize((INNER, INNER), Image.BILINEAR)
    out = np.zeros((SIZE, SIZE), np.float32)
    m = (SIZE - INNER) // 2
    out[m:m + INNER, m:m + INNER] = np.asarray(im, np.float32) / 255.0
    mx = out.max()
    return out / mx if mx > 0 else out


def render_strokes(strokes, res: int = 256) -> np.ndarray:
    """Redraw strokes [[x, y], ...] with a line width relative to the drawing size,
    similar to how Quick, Draw! renders its data (line ~1/14 of the drawing side)."""
    pts = [p for s in strokes for p in s]
    if not pts:
        return np.zeros((SIZE, SIZE), np.float32)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, y0 = min(xs), min(ys)
    side = max(max(xs) - x0, max(ys) - y0, 1)
    k = (res - 1) / side
    width = max(2, int(res / 14))
    pad = width
    img = Image.new("L", (res + 2 * pad, res + 2 * pad), 0)
    d = ImageDraw.Draw(img)
    r = width / 2
    for s in strokes:
        q = [((x - x0) * k + pad, (y - y0) * k + pad) for x, y in s]
        if len(q) > 1:
            d.line(q, fill=255, width=width, joint="curve")
        for x, y in q:
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return normalize(np.asarray(img, np.float32) / 255.0)


def normalize_bitmap_28(arr: np.ndarray) -> np.ndarray:
    """Quick, Draw! 28x28 bitmap (uint8, strokes = bright) -> normalized 32x32."""
    a = arr.reshape(28, 28).astype(np.float32) / 255.0
    if a[[0, -1], :].mean() + a[:, [0, -1]].mean() > 1.0:  # just in case the colors are inverted
        a = 1.0 - a
    big = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((112, 112), Image.BILINEAR),
                     np.float32) / 255.0  # upscale first so the shrink to 24x24 is smooth
    return normalize(big)
