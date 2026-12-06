"""Balloons: glossy balloons with swaying strings rising from below, some behind, some in front."""
import math

import cv2
import numpy as np

from .core import Effect, SpriteBank, blit
from .sprites import BALLOON_COLORS, make_balloon


class BalloonsEffect(Effect):
    name = "Balloons"
    duration = 3.0
    fade_in = 0.3
    fade_out = 0.6
    count = 16

    def __init__(self, w, h):
        super().__init__(w, h)
        self.banks = []
        for c in BALLOON_COLORS:
            spr, knot = make_balloon(c, 420)
            self.banks.append(SpriteBank(spr, angle_step=3))
        self.knot_ratio = knot
        self.p = []
        self.spawned = 0
        self.acc = 0.0

    def on_trigger(self):
        self.spawned = 0
        self.acc = 0.0
        self.total = max(6, int(round(self.count * self.density)))
        self.order = self.rng.permutation(len(self.banks))
        # Spread x positions so balloons don't clump.
        self.lanes = list(self.rng.permutation(np.linspace(0.06, 0.94, self.count)))
        for _ in range(5):            # first wave appears immediately
            self._spawn()

    def _spawn(self):
        r = self.rng
        s = self.s
        z = r.uniform(0.0, 1.0)
        size = (130 + 130 * z) * s
        lane = self.lanes.pop() if self.lanes else r.uniform(0.05, 0.95)
        self.p.append(dict(
            x=lane * self.w + r.normal(0, 25 * s), y=self.h + size * r.uniform(0.1, 0.5),
            vy=-(150 + 130 * z) * s * r.uniform(0.9, 1.1), z=z, size=size,
            bank=int(self.order[self.spawned % len(self.order)]),
            ph=r.uniform(0, 6.28), freq=r.uniform(0.35, 0.6), amp=r.uniform(14, 30) * s, age=0.0,
        ))
        self.spawned += 1

    def step(self, dt):
        if self.emitting and self.spawned < self.total:
            self.acc += dt * (self.total - 5) / (self.duration * 0.7)
            while self.acc >= 1.0 and self.spawned < self.total:
                self.acc -= 1.0
                self._spawn()
        for q in self.p:
            q["age"] += dt
            q["y"] += q["vy"] * dt
        self.p = [q for q in self.p if q["y"] > -q["size"] * 2.2]

    def busy(self):
        return bool(self.p)

    def draw_back(self, bg):
        for q in sorted(self.p, key=lambda q: q["z"]):
            if q["z"] < 0.45:
                self._draw(bg, q, dim=0.82)

    def draw_front(self, img):
        for q in sorted(self.p, key=lambda q: q["z"]):
            if q["z"] >= 0.45:
                self._draw(img, q, dim=1.0)

    def _draw(self, canvas, q, dim):
        t = q["age"]
        w = q["freq"] * 2 * math.pi
        sway = math.sin(q["ph"] + t * w)
        x = q["x"] + sway * q["amp"]
        y = q["y"]
        tilt = -math.cos(q["ph"] + t * w) * q["amp"] * w * 0.35 / self.s   # lean into the motion
        tilt = max(-12.0, min(12.0, tilt))
        size = q["size"]
        # String: hangs from the knot and lags behind the sway.
        a = math.radians(tilt)
        kx = x - math.sin(a) * size * self.knot_ratio
        ky = y + math.cos(a) * size * self.knot_ratio
        L = size * 1.5
        u = np.linspace(0, 1, 18)
        lag = np.sin(q["ph"] + t * w - u * 2.2) - sway
        sx = kx + lag * q["amp"] * 0.8 * u + np.sin(u * 9 + t * 3) * 3 * self.s * u
        sy = ky + u * L
        pts = np.round(np.stack([sx, sy], 1) * 16).astype(np.int32)
        c = 0.78 * dim
        cv2.polylines(canvas, [pts], False, (c, c, c), max(1, int(1.6 * self.s)), cv2.LINE_AA, shift=4)
        pm, al = self.banks[q["bank"]].get(size, tilt)
        if dim < 1.0:
            pm = pm * dim
        blit(canvas, (pm, al), x, y, 1.0)
