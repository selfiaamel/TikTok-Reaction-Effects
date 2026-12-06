"""Confetti: a burst of tumbling paper pieces that flutter down and fill the screen."""
import math

import cv2
import numpy as np

from .core import Effect

PALETTE = np.array([
    (255, 59, 92), (255, 196, 0), (52, 199, 89), (0, 160, 255), (175, 82, 222),
    (255, 149, 0), (90, 220, 230), (255, 120, 190), (250, 250, 250),
], np.float32)[:, ::-1] / 255.0          # RGB -> BGR

MAXP = 700


class ConfettiEffect(Effect):
    name = "Confetti"
    duration = 3.0
    fade_in = 0.2
    fade_out = 0.8
    rate = 50.0

    def __init__(self, w, h):
        super().__init__(w, h)
        self.n = 0
        self.a = {k: np.zeros(MAXP, np.float32) for k in
                  ("x", "y", "vx", "vy", "ang", "spin", "flip", "fspd", "w", "h", "ph", "term")}
        self.col = np.zeros((MAXP, 3), np.float32)
        self.acc = 0.0

    def _spawn(self, n, burst=False):
        n = min(n, MAXP - self.n)
        if n <= 0:
            return
        r = self.rng
        s = self.s
        i = slice(self.n, self.n + n)
        a = self.a
        z = r.uniform(0.5, 1.3, n)
        if burst:
            # Cannons from the two top corners plus a curtain across the top.
            side = r.integers(0, 3, n)
            a["x"][i] = np.where(side == 0, -10, np.where(side == 1, self.w + 10, r.uniform(0, self.w, n)))
            a["y"][i] = np.where(side == 2, r.uniform(-self.h * 0.5, -20, n), r.uniform(-30, self.h * 0.1, n))
            a["vx"][i] = np.where(side == 0, r.uniform(250, 700, n),
                                  np.where(side == 1, -r.uniform(250, 700, n), r.normal(0, 60, n))) * s
            a["vy"][i] = np.where(side == 2, r.uniform(50, 200, n), -r.uniform(50, 350, n)) * s
        else:
            a["x"][i] = r.uniform(-0.05, 1.05, n) * self.w
            a["y"][i] = r.uniform(-60, -10, n) * s
            a["vx"][i] = r.normal(0, 40, n) * s
            a["vy"][i] = r.uniform(60, 160, n) * s
        a["ang"][i] = r.uniform(0, 2 * math.pi, n)
        a["spin"][i] = r.normal(0, 3.0, n)
        a["flip"][i] = r.uniform(0, 2 * math.pi, n)
        a["fspd"][i] = r.uniform(4, 10, n) * r.choice([-1, 1], n)
        a["w"][i] = r.uniform(17, 26, n) * s * z
        a["h"][i] = r.uniform(10, 15, n) * s * z
        a["ph"][i] = r.uniform(0, 2 * math.pi, n)
        a["term"][i] = r.uniform(110, 190, n) * s * z
        self.col[i] = PALETTE[r.integers(0, len(PALETTE), n)]
        self.n += n

    def on_trigger(self):
        self._spawn(int(170 * self.density), burst=True)

    def step(self, dt):
        if self.emitting:
            self.acc += self.rate * self.density * dt
            k = int(self.acc)
            self.acc -= k
            self._spawn(k)
        n = self.n
        if not n:
            return
        a = self.a
        # Air drag pulls velocity toward a slow, fluttering terminal fall.
        drag = math.exp(-2.2 * dt)
        flutter = np.sin(a["ph"][:n] + self.t * 2.5) * 60 * self.s
        a["vx"][:n] = a["vx"][:n] * drag + flutter * (1 - drag)
        a["vy"][:n] = a["vy"][:n] * drag + a["term"][:n] * (1 - drag)
        a["x"][:n] += a["vx"][:n] * dt
        a["y"][:n] += a["vy"][:n] * dt
        a["ang"][:n] += a["spin"][:n] * dt
        a["flip"][:n] += a["fspd"][:n] * dt
        keep = a["y"][:n] < self.h + 30 * self.s
        if not keep.all():
            idx = np.nonzero(keep)[0]
            m = len(idx)
            for v in a.values():
                v[:m] = v[idx]
            self.col[:m] = self.col[idx]
            self.n = m

    def busy(self):
        return self.n > 0

    def draw_front(self, img):
        n = self.n
        if not n:
            return
        a = self.a
        c, s_ = np.cos(a["ang"][:n]), np.sin(a["ang"][:n])
        cf = np.cos(a["flip"][:n])
        hw = a["w"][:n] * 0.5
        hh = a["h"][:n] * 0.5 * np.maximum(np.abs(cf), 0.08)    # 3D flip squashes the piece
        lx = np.stack([-hw, hw, hw, -hw], 1)
        ly = np.stack([-hh, -hh, hh, hh], 1)
        px = a["x"][:n, None] + lx * c[:, None] - ly * s_[:, None]
        py = a["y"][:n, None] + lx * s_[:, None] + ly * c[:, None]
        pts = np.round(np.stack([px, py], 2) * 16).astype(np.int32)
        shade = 0.55 + 0.45 * np.abs(cf)
        glint = np.abs(cf) ** 12 * 0.35
        cols = self.col[:n] * shade[:, None] + glint[:, None]
        for k in range(n):
            col = cols[k]
            cv2.fillConvexPoly(img, pts[k], (float(col[0]), float(col[1]), float(col[2])), cv2.LINE_AA, shift=4)
