"""SYNTHETIC data generator for shapes that are not in Quick, Draw!: rectangle, right triangle,
rhombus, kite, trapezoid, parallelogram, pentagon, heart, semicircle.

Output uses exactly the same format as Quick, Draw!'s numpy_bitmap
(data/quickdraw/<name>.npy, uint8, 28x28 per row), so train.py treats it like real data.

So that the model does not learn "neat drawing = synthetic shape", every drawing is made to look as much as
possible like the hand drawings in Quick, Draw!: random proportions, misplaced corners, curved & shaky sides,
stroke ends that overshoot or don't close, sometimes drawn one side at a time, sometimes with a stray mark.

    python gen_synthetic.py              # 30,000 drawings per shape (~1 minute)
    python gen_synthetic.py --preview    # only save a sample sheet to data/synthetic_preview.png
(train.py generates this data automatically when it is missing, so running this script is optional.)
"""
import argparse
import math
import random
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from model import SYNTHETIC

OUT = Path(__file__).parent / "data" / "quickdraw"
STROKE_W = 12   # stroke width on a 256 px canvas (calibrated so the 'ink' matches real Quick, Draw! data)


# ------------------------------------------------------------------ base shapes (corner points)
def trapezoid():
    """Wide bottom, shorter parallel top. Variants: isosceles, right-angled, freely slanted."""
    top = random.uniform(0.35, 0.72)
    h = random.uniform(0.42, 0.8)
    r = random.random()
    if r < 0.6:
        off = (1 - top) / 2                          # isosceles
    elif r < 0.85:
        off = random.choice([0, 1 - top])            # right-angled (left/right)
    else:
        off = random.uniform(0.05, 1 - top - 0.05)   # free
    pts = [(0, h), (1, h), (off + top, 0), (off, 0)]
    if random.random() < 0.1:                        # occasionally upside down (wide side on top)
        pts = [(x, h - y) for x, y in pts]
    return pts


def parallelogram():
    """Flat, parallel top & bottom with parallel slanted sides (not standing on a corner like a rhombus)."""
    w, h = 1.0, random.uniform(0.4, 0.8)
    s = random.uniform(0.2, 0.45) * random.choice([-1, 1])
    x0 = max(0, -s)
    return [(x0, h), (x0 + w, h), (x0 + w + s, 0), (x0 + s, 0)]


def pentagon():
    """A (nearly) regular pentagon, point up."""
    rot = -math.pi / 2 + math.radians(random.uniform(-10, 10))
    pts = []
    for k in range(5):
        r = random.uniform(0.92, 1.08)
        a = rot + 2 * math.pi * k / 5
        pts.append((r * math.cos(a), r * math.sin(a) * random.uniform(0.95, 1.05)))
    asp = random.uniform(0.85, 1.15)
    return [(x * asp, y) for x, y in pts]


def rectangle():
    """A clearly elongated rectangle (side ratio 1.6–3), sometimes standing upright."""
    h = random.uniform(0.33, 0.62)
    pts = [(0, 0), (1, 0), (1, h), (0, h)]
    return [(y, x) for x, y in pts] if random.random() < 0.25 else pts


def right_triangle():
    """Right angle mostly at the bottom left/right; both legs vertical & horizontal."""
    w, h = 1.0, random.uniform(0.55, 1.5)
    corner = random.choices(["left-bottom", "right-bottom", "left-top", "right-top"], [45, 35, 10, 10])[0]
    cx = 0 if "left" in corner else w
    cy = h if "bottom" in corner else 0
    return [(cx, cy), (w - cx, cy), (cx, h - cy)]


def rhombus():
    """A rhombus standing on a corner; the left & right points sit at half height."""
    h = random.uniform(1.0, 1.8) if random.random() < 0.75 else random.uniform(0.6, 1.0)
    m = h * random.uniform(0.47, 0.53)
    return [(0.5, 0), (1, m), (0.5, h), (0, m)]


def kite():
    """A kite: short top part, long bottom part (left/right points well above the middle)."""
    h = random.uniform(1.25, 1.9)
    m = h * random.uniform(0.22, 0.36)
    return [(0.5, 0), (1, m), (0.5, h), (0, m)]


def heart():
    """The classic heart curve, with varied lobe width and bottom sharpness."""
    sy = random.uniform(0.8, 1.2)
    lobe = random.uniform(-2.0, 2.0)
    left, right = random.uniform(0.82, 1.18), random.uniform(0.82, 1.18)   # hands are rarely symmetric
    pts = []
    for i in range(48):
        t = 2 * math.pi * i / 48
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - (5 + lobe) * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        k = left if x < 0 else right
        pts.append((x * k, y * sy * (0.9 + 0.1 * k)))
    return pts          # starts at the top dip (t=0), clockwise


def semicircle():
    """A half circle + its diameter. Mostly a dome (base at the bottom), sometimes a bowl or facing sideways."""
    pts = [(math.cos(math.pi + math.pi * i / 24), math.sin(math.pi + math.pi * i / 24) * random.uniform(0.97, 1.03))
           for i in range(25)]
    pts += [(1 - 2 * i / 8, 0) for i in range(1, 8)]      # diameter (base)
    r = random.random()
    if r < 0.25:
        pts = [(x, -y) for x, y in pts]                    # bowl
    elif r < 0.37:
        pts = [(y, x) for x, y in pts]                     # facing left/right
    return pts


SHAPES = {"rectangle": rectangle, "right_triangle": right_triangle, "rhombus": rhombus, "kite": kite,
          "trapezoid": trapezoid, "parallelogram": parallelogram, "pentagon": pentagon}
CURVES = {"heart": heart, "semicircle": semicircle}
DIAGONALS = {"rhombus": 0.08, "kite": 0.25}   # chance of being drawn with crossing lines inside


# ------------------------------------------------------------------ "human hand style"
def edge(a, b, n, bow, wobble):
    """One side: a line from a to b that bends slightly (bow) and shakes (wobble)."""
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0) or 1e-6
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    pts = []
    for i in range(n + 1):
        t = i / n
        d = bow * L * math.sin(math.pi * t) + random.gauss(0, wobble)
        pts.append((x0 + (x1 - x0) * t + nx * d, y0 + (y1 - y0) * t + ny * d))
    return pts


def extend(a, b, amount):
    """Extend (amount>0) or shorten (amount<0) end b of segment a->b."""
    (x0, y0), (x1, y1) = a, b
    return (x1 + (x1 - x0) * amount, y1 + (y1 - y0) * amount)


def humanize(verts):
    # overall shape: rotate slightly, skew, change aspect ratio
    ang = math.radians(random.uniform(-8, 8))
    sk = random.uniform(-0.08, 0.08)
    sx = random.uniform(0.88, 1.12)
    v = [((x + sk * y) * sx, y) for x, y in verts]
    v = [(x * math.cos(ang) - y * math.sin(ang), x * math.sin(ang) + y * math.cos(ang)) for x, y in v]
    size = max(max(p[0] for p in v) - min(p[0] for p in v), max(p[1] for p in v) - min(p[1] for p in v))
    v = [(x + random.gauss(0, 0.03 * size), y + random.gauss(0, 0.03 * size)) for x, y in v]   # misplaced corners

    n = len(v)
    wob = random.uniform(0.002, 0.012) * size
    bows = [random.gauss(0, 0.035) for _ in range(n)]
    mode = random.random()
    strokes = []
    if mode < 0.65:
        # one continuous stroke; its end overshoots or stops before the start point
        start = random.randrange(n)
        order = [v[(start + k) % n] for k in range(n + 1)]
        s = []
        for k in range(n):
            seg = edge(order[k], order[k + 1], 8, bows[k], wob)
            s += seg if not s else seg[1:]
        close = random.uniform(-0.12, 0.12)
        if close > 0:
            s += edge(order[0], extend(order[1], order[0], -1 + close), 3, 0, wob)[1:]  # past the start point
        else:
            cut = int(len(s) * (1 + close / n))
            s = s[:max(cut, len(s) - 4)]
        strokes.append(s)
    elif mode < 0.85:
        # two strokes (e.g. drawn "left" then "right")
        k = random.randrange(1, n)
        ring = v + [v[0]]
        for part in (ring[:k + 1], ring[k:]):
            s = []
            for i in range(len(part) - 1):
                seg = edge(part[i], part[i + 1], 8, bows[i % n], wob)
                s += seg if not s else seg[1:]
            strokes.append(s)
    else:
        # one stroke per side, ends overshooting / falling short
        for k in range(n):
            a, b = v[k], v[(k + 1) % n]
            a2 = extend(b, a, random.uniform(-0.06, 0.1))
            b2 = extend(a, b, random.uniform(-0.06, 0.1))
            strokes.append(edge(a2, b2, 8, bows[k], wob))
    if random.random() < 0.05:   # a small stray mark, like in the real data
        cx, cy = random.choice(v)
        strokes.append([(cx, cy), (cx + random.gauss(0, .08 * size), cy + random.gauss(0, .08 * size))])
    return strokes


def _transform(pts):
    """Rotate, skew, change aspect ratio slightly (same as humanize)."""
    ang = math.radians(random.uniform(-8, 8))
    sk = random.uniform(-0.08, 0.08)
    sx = random.uniform(0.88, 1.12)
    v = [((x + sk * y) * sx, y) for x, y in pts]
    return [(x * math.cos(ang) - y * math.sin(ang), x * math.sin(ang) + y * math.cos(ang)) for x, y in v]


def humanize_curve(pts):
    """For curved shapes (dense, closed points): smooth low-frequency distortion + shake,
    then drawn as one stroke (overshooting / not closed) or two strokes (left & right)."""
    v = _transform(pts)
    size = max(max(p[0] for p in v) - min(p[0] for p in v), max(p[1] for p in v) - min(p[1] for p in v))
    n = len(v)
    waves = [(random.randint(1, 3), random.uniform(0, 2 * math.pi), random.gauss(0, 0.035 * size)) for _ in range(2)]
    wob = random.uniform(0.002, 0.01) * size
    out = []
    for i, (x, y) in enumerate(v):
        t = 2 * math.pi * i / n
        dx = sum(a * math.cos(f * t + p) for f, p, a in waves) + random.gauss(0, wob)
        dy = sum(a * math.sin(f * t + p * 1.3) for f, p, a in waves) + random.gauss(0, wob)
        out.append((x + dx, y + dy))
    mode = random.random()
    if mode < 0.65:
        start = random.randrange(n) if random.random() < 0.5 else 0
        ring = out[start:] + out[:start]
        extra = random.randint(-2, 3)                       # less / more than one full turn
        s = ring + ring[:max(1, 1 + extra)] if extra >= 0 else ring[:extra]
        strokes = [s]
    else:
        half = n // 2                                       # two strokes: "left" then "right", meeting at the bottom
        strokes = [out[:half + 1], out[half:] + out[:1]]
    if random.random() < 0.05:
        cx, cy = random.choice(out)
        strokes.append([(cx, cy), (cx + random.gauss(0, .08 * size), cy + random.gauss(0, .08 * size))])
    return strokes


def add_diagonals(strokes, verts):
    """Crossing lines (a kite frame): top-bottom and left-right, ends slightly off."""
    pts = [p for s in strokes for p in s]
    size = max(max(p[0] for p in pts) - min(p[0] for p in pts), 1e-6)
    j = lambda p: (p[0] + random.gauss(0, 0.03 * size), p[1] + random.gauss(0, 0.03 * size))
    # the humanized corners are not known exactly; use the extreme points of the strokes
    top = min(pts, key=lambda p: p[1]); bot = max(pts, key=lambda p: p[1])
    lef = min(pts, key=lambda p: p[0]); rig = max(pts, key=lambda p: p[0])
    return strokes + [edge(j(top), j(bot), 6, 0, 0.004 * size), edge(j(lef), j(rig), 6, 0, 0.004 * size)]


def make(name):
    if name in CURVES:
        return humanize_curve(CURVES[name]())
    verts = SHAPES[name]()
    strokes = humanize(verts)
    if random.random() < DIAGONALS.get(name, 0):
        strokes = add_diagonals(strokes, verts)
    return strokes


def render28(strokes):
    """Render like Quick, Draw!'s numpy_bitmap: scale to 256 px (longest side), then shrink to 28x28."""
    pts = [p for s in strokes for p in s]
    x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
    side = max(max(p[0] for p in pts) - x0, max(p[1] for p in pts) - y0) or 1
    w = int(STROKE_W * random.uniform(0.8, 1.25))
    m = w // 2 + 2
    img = Image.new("L", (256, 256), 0)
    d = ImageDraw.Draw(img)
    k = (255 - 2 * m) / side
    for s in strokes:
        d.line([((x - x0) * k + m, (y - y0) * k + m) for x, y in s], fill=255, width=w, joint="curve")
    return np.asarray(img.resize((28, 28), Image.BILINEAR), np.uint8).reshape(-1)


def generate(name, n, seed=0):
    random.seed(zlib.crc32(name.encode()) + seed)
    return np.stack([render28(make(name)) for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--preview", action="store_true", help="save a sample sheet of drawings")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in [] if args.preview else SYNTHETIC:
        arr = generate(name, args.n)
        np.save(OUT / f"{name}.npy", arr)
        print(f"  {name:14s} {len(arr)} synthetic drawings -> {OUT / (name + '.npy')}")
    if args.preview:
        rows = [np.concatenate([generate(n, 14, seed=7)[i].reshape(28, 28) for i in range(14)], 1)
                for n in SYNTHETIC]
        Image.fromarray(255 - np.concatenate(rows, 0)).resize((14 * 28 * 3, len(rows) * 28 * 3), Image.NEAREST) \
            .save(OUT.parent / "synthetic_preview.png")
        print("Sample sheet: data/synthetic_preview.png")


if __name__ == "__main__":
    main()
