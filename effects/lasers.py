"""Laser Light Show: sweeping volumetric beams from behind the person, beat pulse, haze."""
import math

import cv2
import numpy as np

from .core import Effect, add_blob, add_light, fractal_noise, radial_blob

PALETTE = [
    np.array([0.55, 0.12, 1.00], np.float32),   # red / pink
    np.array([0.08, 0.78, 1.00], np.float32),   # gold
    np.array([0.25, 1.00, 0.30], np.float32),   # green
    np.array([1.00, 0.88, 0.12], np.float32),   # cyan
]

# origin (fraction of w, h), pointing angle (deg, 0 = up), fan spread, beams, sweep amp/freq/phase
RIGS = [
    dict(o=(0.50, 0.80), base=0, spread=150, n=7, amp=20, freq=0.33, ph=0.0),
    dict(o=(0.05, 1.02), base=34, spread=46, n=5, amp=24, freq=0.50, ph=1.3),
    dict(o=(0.95, 1.02), base=-34, spread=46, n=5, amp=-24, freq=0.50, ph=1.3),
    dict(o=(0.50, -0.04), base=180, spread=120, n=6, amp=28, freq=0.27, ph=0.7),
]

BPM = 124.0


class LasersEffect(Effect):
    name = "Laser Show"
    duration = 6.0
    fade_in = 0.5
    fade_out = 1.0

    def __init__(self, w, h):
        super().__init__(w, h)
        self.hw, self.hh = w // 2, h // 2
        self.rig_layer = np.zeros((self.hh, self.hw, 3), np.float32)
        self.total = np.zeros((self.hh, self.hw, 3), np.float32)
        self.L = math.hypot(self.hw, self.hh) * 1.3
        yy, xx = np.mgrid[0:self.hh, 0:self.hw].astype(np.float32)
        self.falloff = []
        for rig in RIGS:
            ox, oy = rig["o"][0] * self.hw, rig["o"][1] * self.hh
            d = np.hypot(xx - ox, yy - oy)
            f = 0.22 + 0.78 * np.exp(-d / (0.85 * self.hh))
            self.falloff.append(cv2.merge([f, f, f]))
        haze = fractal_noise(self.hh, self.hw + 400, self.rng, octaves=5, base=4)
        self.haze = (0.55 + 0.6 * haze).astype(np.float32)
        self.flare = radial_blob(int(90 * self.s), 3.0)
        self.colors = PALETTE[:]

    def _pulse(self):
        beat = self.t * BPM / 60.0
        return 0.72 + 0.28 * math.exp(-(beat % 1.0) * 5.0)

    def _rig_color(self, i):
        bar = int(self.t * BPM / 60.0 / 4.0)          # colours rotate every 4 beats
        return PALETTE[(i + bar) % len(PALETTE)]

    def grade(self, img):
        k = self.level
        if k > 0:
            cv2.multiply(img, (1.0 - 0.12 * k,) * 3 + (0.0,), dst=img)

    def draw_back(self, bg):
        k = self.level
        if k <= 0:
            return
        pulse = self._pulse()
        cv2.multiply(bg, (1.0 - 0.42 * k,) * 3 + (0.0,), dst=bg)
        self.total.fill(0)
        t = self.t
        for i, rig in enumerate(RIGS):
            col = self._rig_color(i)
            ox, oy = rig["o"][0] * self.hw, rig["o"][1] * self.hh
            sweep = rig["amp"] * math.sin(2 * math.pi * rig["freq"] * t + rig["ph"])
            breathe = 0.85 + 0.15 * math.sin(t * 0.9 + rig["ph"])
            self.rig_layer.fill(0)
            n = rig["n"]
            for j in range(n):
                frac = j / (n - 1) - 0.5 if n > 1 else 0.0
                a = math.radians(rig["base"] + sweep + rig["spread"] * frac * breathe)
                self._beam(self.rig_layer, ox, oy, a, col)
            cv2.multiply(self.rig_layer, self.falloff[i], dst=self.rig_layer)
            cv2.add(self.total, self.rig_layer, dst=self.total)
        off = int(t * 22 * self.s) % 400
        cv2.multiply(self.total, cv2.merge([self.haze[:, off:off + self.hw]] * 3), dst=self.total)
        add_light(bg, self.total, gain=1.15 * k * pulse, bloom=1.1 * k * pulse)

        for i, rig in enumerate(RIGS):
            ox, oy = rig["o"][0] * self.w, rig["o"][1] * self.h
            add_blob(bg, self.flare, ox, min(max(oy, 0), self.h), self._rig_color(i) * 0.6 + 0.4,
                     1.3 * k * pulse)
        wash = sum(self._rig_color(i) for i in range(len(RIGS))) / len(RIGS)
        cv2.add(bg, tuple(float(c) * 0.05 * k * pulse for c in wash) + (0.0,), dst=bg)

    def _beam(self, layer, ox, oy, a, col):
        dx, dy = math.sin(a), -math.cos(a)
        ex, ey = ox + dx * self.L, oy + dy * self.L
        px, py = -dy, dx
        wend = self.L * 0.032
        cone = np.array([[ox, oy], [ex + px * wend, ey + py * wend], [ex - px * wend, ey - py * wend]])
        cv2.fillConvexPoly(layer, np.round(cone * 16).astype(np.int32),
                           tuple(float(c) * 0.09 for c in col), cv2.LINE_AA, shift=4)
        p0 = (int(ox * 16), int(oy * 16))
        p1 = (int(ex * 16), int(ey * 16))
        cv2.line(layer, p0, p1, tuple(float(c) * 0.28 for c in col), max(2, int(4 * self.s)), cv2.LINE_AA, shift=4)
        core = col * 0.8 + 0.35
        cv2.line(layer, p0, p1, tuple(float(c) for c in core), 1, cv2.LINE_AA, shift=4)

    def rim(self):
        if self.level <= 0:
            return None
        return self._rig_color(0) * 0.8 + 0.2, 0.75 * self.level * self._pulse()
