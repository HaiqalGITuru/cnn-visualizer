"""CNN Visualizer server — ONE OBJECT (shapes) version.

Flow: strokes from the tablet -> rendered & normalized to 32x32 (prep.py) -> ShapeCNN
      -> the activations of ALL layers are sent to the big screen and animated step by step.

Run:  python server.py
"""
import argparse
import json
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import CLASSES, SHAPES, ShapeCNN
from prep import normalize_bitmap_28, render_strokes

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.pt"
DEFAULT_CONFIG = {
    "title": "CNN Visualizer", "subtitle": "", "call_to_action": "Draw one shape on the tablet, then press RECOGNIZE",
    "demo_after_seconds": 20, "tablet_clear_after_seconds": 90, "speed": 1.0, "save_history": True,
    "sound": True, "volume": 0.8, "volume_demo": 0.35, "math_panel": True,
}
try:
    CONFIG = {**DEFAULT_CONFIG, **json.loads((BASE / "config.json").read_text(encoding="utf-8"))}
except FileNotFoundError:
    CONFIG = dict(DEFAULT_CONFIG)

if not MODEL_PATH.exists():
    raise SystemExit("model.pt not found. Run:  python download_quickdraw.py  then  python train.py")
ckpt = torch.load(MODEL_PATH, map_location="cpu")
model = ShapeCNN()
model.load_state_dict(ckpt["state_dict"])
model.eval()

app = FastAPI(title="CNN Visualizer — Shapes")


@app.middleware("http")
async def no_cache(request, call_next):
    """Make the browser always check for the latest files (changes show up without clearing the cache)."""
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-cache"
    return resp

clients: set[WebSocket] = set()
last_result: dict | None = None


def flat(t, digits=3):
    """Flatten & normalize to 0..1 per layer (easy to color in 3D)."""
    t = torch.as_tensor(t).float().flatten()
    m = t.max().item()
    if m > 0:
        t = t / m
    return [round(v, digits) for v in t.tolist()]


def rnd(t, digits=3):
    """Flatten without normalizing (actual values), rounded."""
    return [round(v, digits) for v in torch.as_tensor(t).float().flatten().tolist()]


@torch.no_grad()
def run(x: np.ndarray, origin: str, **extra) -> dict:
    logits, acts = model(torch.from_numpy(x)[None, None].float(), return_acts=True)
    probs = F.softmax(logits, 1)[0]
    order = probs.argsort(descending=True).tolist()
    return {
        "origin": origin, "empty": False,
        "input": flat(x),
        "layers": {"input": flat(x), **{k: flat(acts[k][0]) for k in ("conv1", "conv2", "conv3", "conv4", "flat", "fc")},
                   "out": [round(v, 4) for v in probs.tolist()]},
        # ACTUAL (un-normalized) values for the math panel on the big screen
        "raw": {"input": rnd(x), **{k: rnd(acts[k][0]) for k in ("conv1", "conv2", "conv3", "conv4", "fc")}},
        "logits": rnd(logits[0]),
        "top": [{"index": i, "name": CLASSES[i][0], "label": CLASSES[i][1], "prob": round(float(probs[i]), 4)}
                for i in order[:5]],
        **extra,
    }


# ---------------------------------------------------------------- automatic demo (real test data)
demo_bank: dict[int, np.ndarray] = {}


@torch.no_grad()
def load_demo_bank():
    """Take the last 10% of each class (the TEST split, never used for training), prefer real drawings,
    and keep the ones the model recognizes confidently."""
    from dataset import load_class
    per_class = ckpt.get("per_class", 30000)
    for k, (name, _) in enumerate(CLASSES):
        try:
            raw, real = load_class(name, per_class)
        except (SystemExit, FileNotFoundError):
            continue
        n_te = max(1, len(raw) // 10)
        raw, real = raw[-n_te:], real[-n_te:]
        if real.any():
            raw = raw[real]
        cand = raw[:400]
        xs = np.stack([normalize_bitmap_28(r) for r in cand])
        p = F.softmax(model(torch.from_numpy(xs)[:, None]), 1)
        good = ((p.argmax(1) == k) & (p[:, k] > 0.85)).numpy()
        if good.any():
            demo_bank[k] = xs[good]


# ---------------------------------------------------------------- routes
async def broadcast(msg: dict):
    for ws in list(clients):
        try:
            await ws.send_json(msg)
        except Exception:
            clients.discard(ws)


class PredictRequest(BaseModel):
    strokes: list[list[list[float]]]
    origin: str = ""


@app.get("/api/meta")
def meta():
    r = lambda t, d=3: np.round(t.detach().numpy().astype(float), d).tolist()
    return {
        "classes": [{"name": n, "label": l} for n, l in CLASSES],
        "shapes": SHAPES,
        "acc": ckpt.get("acc"),
        "config": CONFIG,
        "demo": bool(demo_bank),
        # convolution kernels [C_out][C_in][3][3] and dense weights — used for the flying-filter animation
        "weights": {
            **{k: r(getattr(model, k).weight) for k in ("conv1", "conv2", "conv3", "conv4")},
            "fc": r(model.fc.weight), "out": r(model.out.weight),
        },
        "bias": {k: r(getattr(model, k).bias) for k in ("conv1", "conv2", "conv3", "conv4", "fc", "out")},
    }


def save_history(strokes, result):
    folder = BASE / "history"
    folder.mkdir(exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "result": result["top"][0]["label"], "strokes": strokes}
    with open(folder / f"{time.strftime('%Y-%m-%d')}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.post("/api/predict")
async def predict(req: PredictRequest):
    global last_result
    strokes = [s for s in req.strokes if s][:300]
    if not strokes:
        result = {"origin": req.origin, "empty": True}
    else:
        result = run(render_strokes(strokes), req.origin)
        if CONFIG["save_history"]:
            try:
                save_history(strokes, result)
            except OSError:
                pass
    last_result = result
    await broadcast(result)
    return result


@app.get("/api/demo")
def demo(i: int = 0):
    if not demo_bank:
        raise HTTPException(404, "Demo not available (Quick, Draw! data not found)")
    keys = sorted(demo_bank)
    k = keys[i % len(keys)]
    x = demo_bank[k][random.randrange(len(demo_bank[k]))]
    return run(x, "demo", demo=True)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")


def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    print("Loading demo drawings...")
    load_demo_bank()
    ip = local_ip()
    acc = ckpt.get("acc")
    print("\n  CNN Visualizer — Shapes" + (f"  (test accuracy {acc * 100:.1f}%)" if acc else ""))
    print(f"  Classes          : {', '.join(l for _, l in CLASSES)}")
    print(f"  Automatic demo   : {'on' if demo_bank else 'off (no data)'}")
    print(f"  Laptop           : http://localhost:{args.port}")
    print(f"  Tablet (drawing) : http://{ip}:{args.port}/?mode=draw")
    print(f"  TV / big screen  : http://{ip}:{args.port}/?mode=view\n")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
