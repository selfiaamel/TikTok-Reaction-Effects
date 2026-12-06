"""Offline effect preview: renders every effect over a synthetic scene (no webcam needed).

Saves a 2x2 contact sheet per effect to preview_out/ and prints render time per frame.
Useful for tuning visuals:  python tools/preview.py [--only lasers] [--size 1280x720]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compositor import Compositor  # noqa: E402
from effects import EFFECT_KEYS, EffectManager  # noqa: E402


def synthetic_scene(w, h):
    """A dim room with a person silhouette. Returns (frame uint8, mask float32)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.zeros((h, w, 3), np.float32)
    bg[:] = (0.42, 0.45, 0.50)
    bg *= (0.75 + 0.35 * (1 - yy / h))[..., None]
    cv2.rectangle(bg, (int(w * 0.06), int(h * 0.18)), (int(w * 0.26), int(h * 0.62)), (0.55, 0.62, 0.70), -1)
    cv2.rectangle(bg, (int(w * 0.74), int(h * 0.25)), (int(w * 0.95), int(h * 0.9)), (0.25, 0.30, 0.38), -1)
    cv2.rectangle(bg, (0, int(h * 0.82)), (w, h), (0.30, 0.34, 0.40), -1)

    m = np.zeros((h, w), np.float32)
    cx = w * 0.5
    cv2.ellipse(m, (int(cx), int(h * 0.36)), (int(h * 0.12), int(h * 0.155)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.rectangle(m, (int(cx - h * 0.05), int(h * 0.45)), (int(cx + h * 0.05), int(h * 0.58)), 1.0, -1)
    torso = np.array([[cx - h * 0.34, h], [cx - h * 0.30, h * 0.66], [cx - h * 0.18, h * 0.57],
                      [cx + h * 0.18, h * 0.57], [cx + h * 0.30, h * 0.66], [cx + h * 0.34, h]], np.int32)
    cv2.fillPoly(m, [torso], 1.0, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)

    person = np.zeros_like(bg)
    person[:] = (0.20, 0.22, 0.55)                       # shirt
    head = (yy < h * 0.52)
    person[head] = (0.55, 0.65, 0.85)                    # skin
    person *= (0.7 + 0.4 * (1 - np.abs(xx - cx) / (h * 0.4)).clip(0, 1))[..., None]
    img = bg * (1 - m[..., None]) + person * m[..., None]
    return np.clip(img * 255, 0, 255).astype(np.uint8), m


def main():
    cv2.setNumThreads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--times", default="0.4,1.2,2.4,3.6")
    ap.add_argument("--out", default="preview_out")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    times = [float(t) for t in args.times.split(",")]
    os.makedirs(args.out, exist_ok=True)

    frame, mask = synthetic_scene(w, h)
    mask_small = cv2.resize(mask, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    anchors = {"hearts": (w * 0.5, h * 0.62), "thumbs_up": (w * 0.70, h * 0.45),
               "thumbs_down": (w * 0.70, h * 0.45)}

    for key, cls in EFFECT_KEYS:
        if args.only and key != args.only:
            continue
        fx = EffectManager(w, h)
        comp = Compositor(w, h)
        fx.trigger(key, anchors.get(key))
        dt = 1 / 30
        shots, cost = [], []
        t = 0.0
        while len(shots) < len(times):
            t += dt
            t0 = time.perf_counter()
            fx.update(dt)
            out = comp.compose(frame, fx.active(), mask_small)
            cost.append(time.perf_counter() - t0)
            if t >= times[len(shots)] - 1e-6:
                shot = out.copy()
                cv2.putText(shot, f"{cls.name}  t={t:.1f}s", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
                shots.append(shot)
        sheet = np.vstack([np.hstack(shots[0:2]), np.hstack(shots[2:4])])
        sheet = cv2.resize(sheet, (w, h), interpolation=cv2.INTER_AREA)
        path = os.path.join(args.out, f"{key}.png")
        cv2.imwrite(path, sheet)
        c = np.array(cost) * 1000
        print(f"{key:12s} update+compose avg {c.mean():5.1f} ms  p95 {np.percentile(c, 95):5.1f} ms  -> {path}")


if __name__ == "__main__":
    main()
