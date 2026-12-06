"""Fireworks: rockets that burst into glowing sparks with gravity, drag, trails and flashes."""
import math

import cv2
import numpy as np

from .core import Effect, add_light, splat

COLORS = [
    np.array([0.25, 0.25, 1.00], np.float32),   # red
    np.array([0.20, 0.80, 1.00], np.float32),   # gold
    np.array([0.30, 1.00, 0.35], np.float32),   # green
    np.array([1.00, 0.70, 0.25], np.float32),   # blue
    np.array([1.00, 0.35, 0.95], np.float32),   # magenta
    np.array([1.00, 0.95, 0.40], np.float32),   # cyan
    np.array([0.85, 0.90, 1.00], np.float32),   # white-warm
]
GOLD = np.array([0.35, 0.75, 1.0], np.float32)

MAXP = 4000


class FireworksEffect(Effect):
    name = "Fireworks"
    duration = 5.0
    fade_in = 0.3
    fade_out = 1.2

    def __init__(self, w, h):
        super().__init__(w, h)
        self.hw, self.hh = w // 2, h // 2
        self.trail = np.zeros((self.hh, self.hw, 3), np.float32)
        self.qw, self.qh = w // 8, h // 8
        self.flash_layer = np.zeros((self.qh, self.qw, 3), np.float32)
        self._clear()

    def _clear(self):
        self.n = 0
        self.pos = np.zeros((MAXP, 2), np.float32)
        self.vel = np.zeros((MAXP, 2), np.float32)
        self.col = np.zeros((MAXP, 3), np.float32)
        self.age = np.zeros(MAXP, np.float32)
        self.life = np.ones(MAXP, np.float32)
        self.drag = np.ones(MAXP, np.float32)
        self.grav = np.ones(MAXP, np.float32)
        self.twinkle = np.zeros(MAXP, bool)
        self.rockets = []
        self.flashes = []
        self.next_launch = 0.0

    def on_trigger(self):
        if self.n == 0 and not self.rockets:
            self.trail.fill(0)
        self.next_launch = self.t
        # Instant burst so the effect answers the gesture right away, then rockets follow.
        self._burst(self.rng.uniform(0.25, 0.75) * self.w, self.rng.uniform(0.15, 0.35) * self.h)
        for _ in range(2):
            self._launch(delay=self.rng.uniform(0.05, 0.3))

    def busy(self):
        return self.n > 0 or bool(self.rockets) or bool(self.flashes) or self.trail.max() > 0.01

    # ------------------------------------------------------------------ spawning
    def _launch(self, delay=0.0):
        r = self.rng
        x = r.uniform(0.12, 0.88) * self.w
        ty = r.uniform(0.12, 0.45) * self.h
        h = self.h + 10 - ty
        g = 1300 * self.s
        vy = -math.sqrt(2 * g * h)                    # reach exactly the burst height
        self.rockets.append(dict(x=x, y=self.h + 10, vx=r.normal(0, 25) * self.s, vy=vy, g=g,
                                 delay=delay, ty=ty))

    def _burst(self, x, y):
        r = self.rng
        kind = r.choice(["peony", "peony", "ring", "willow", "crossette"])
        n = {"peony": 220, "ring": 120, "willow": 170, "crossette": 160}[kind]
        n = min(int(n * self.density), MAXP - self.n)
        if n <= 0:
            return
        c1 = COLORS[r.integers(len(COLORS))]
        c2 = COLORS[r.integers(len(COLORS))] if r.random() < 0.45 else c1
        th = r.uniform(0, 2 * math.pi, n)
        if kind == "ring":
            sp = np.full(n, 430.0) * r.uniform(0.97, 1.03, n)
        else:
            # Points on a sphere projected to 2D give a natural dense-centre burst.
            u = r.uniform(-1, 1, n)
            sp = 470.0 * np.sqrt(1 - u * u) * r.uniform(0.85, 1.05, n)
        sp *= self.s * r.uniform(0.85, 1.15)
        i = slice(self.n, self.n + n)
        self.pos[i] = (x, y)
        self.vel[i, 0] = np.cos(th) * sp
        self.vel[i, 1] = np.sin(th) * sp
        cols = np.where((np.arange(n) % 2 == 0)[:, None], c1, c2)
        if kind == "willow":
            cols[:] = GOLD
        self.col[i] = cols * r.uniform(0.85, 1.15, (n, 1))
        self.age[i] = 0
        self.life[i] = r.uniform(1.3, 2.1, n) * (1.6 if kind == "willow" else 1.0)
        self.drag[i] = 2.4 if kind == "willow" else 1.5
        self.grav[i] = (160 if kind == "willow" else 110) * self.s
        self.twinkle[i] = r.random(n) < (0.6 if kind in ("crossette", "willow") else 0.25)
        self.n += n
        self.flashes.append([x, y, (c1 + c2) * 0.5 * 0.7 + 0.3, 0.0])

    # ------------------------------------------------------------------ update
    def step(self, dt):
        if self.emitting and self.t >= self.next_launch:
            for _ in range(1 if self.rng.random() < 0.6 else 2):
                self._launch(delay=self.rng.uniform(0, 0.15))
            self.next_launch = self.t + self.rng.uniform(0.45, 0.8) / self.density

        # Trails decay (frame-rate independent).
        self.trail *= 0.84 ** (dt * 30.0)
        batch = []          # (xs, ys, colours), splatted together once per frame

        keep = []
        for rk in self.rockets:
            if rk["delay"] > 0:
                rk["delay"] -= dt
                keep.append(rk)
                continue
            px, py = rk["x"], rk["y"]
            rk["vy"] += rk["g"] * dt
            rk["x"] += rk["vx"] * dt
            rk["y"] += rk["vy"] * dt
            k = 6
            xs = np.linspace(px, rk["x"], k) * 0.5
            ys = np.linspace(py, rk["y"], k) * 0.5
            batch.append((xs, ys, np.tile(GOLD * 0.7, (k, 1))))
            if rk["vy"] >= -40 * self.s or rk["y"] <= rk["ty"]:
                self._burst(rk["x"], rk["y"])
            else:
                keep.append(rk)
        self.rockets = keep

        n = self.n
        if n:
            prev = self.pos[:n].copy()
            self.vel[:n] *= np.exp(-self.drag[:n] * dt)[:, None]
            self.vel[:n, 1] += self.grav[:n] * dt
            self.pos[:n] += self.vel[:n] * dt
            self.age[:n] += dt
            alive = self.age[:n] < self.life[:n]
            self._splat_particles(prev, n, batch)
            if not alive.all():
                idx = np.nonzero(alive)[0]
                m = len(idx)
                for arr in (self.pos, self.vel, self.col, self.age, self.life, self.drag, self.grav, self.twinkle):
                    arr[:m] = arr[idx]
                self.n = m

        if batch:
            splat(self.trail, *(np.concatenate(part) for part in zip(*batch)))

        for f in self.flashes:
            f[3] += dt
        self.flashes = [f for f in self.flashes if f[3] < 0.6]

    def _splat_particles(self, prev, n, batch):
        u = self.age[:n] / self.life[:n]
        b = np.clip(1.0 - u, 0, 1) ** 1.6
        tw = self.twinkle[:n] & (u > 0.45)
        if tw.any():
            b[tw] *= (self.rng.random(tw.sum()) > 0.5) * 1.6
        k = 3
        bright = (self.col[:n] * (b * 1.3)[:, None]).astype(np.float32)
        for j in range(k):
            f = (j + 1) / k
            p = prev + (self.pos[:n] - prev) * f
            batch.append((p[:, 0] * 0.5, p[:, 1] * 0.5, bright / k))

    # ------------------------------------------------------------------ render
    def grade(self, img):
        k = self.level
        if k > 0:
            cv2.multiply(img, (1.0 - 0.10 * k,) * 3 + (0.0,), dst=img)

    def draw_back(self, bg):
        k = self.level
        if k > 0:
            cv2.multiply(bg, (1.0 - 0.38 * k,) * 3 + (0.0,), dst=bg)
        if self.flashes:
            # Burst flashes: soft light painted at 1/8 res, blurred, upscaled.
            fl = self.flash_layer
            fl.fill(0)
            for x, y, c, age in self.flashes:
                g = 0.5 * math.exp(-age * 7.0)
                cv2.circle(fl, (int(x / 8), int(y / 8)), int(self.qh * 0.22), tuple(float(v * g) for v in c), -1)
            cv2.GaussianBlur(fl, (0, 0), self.qh * 0.18, dst=fl)
            add_light(bg, fl, gain=1.0, bloom=0.0)
        add_light(bg, self.trail, gain=1.5, bloom=1.4, wide=1.2)

    def rim(self):
        if not self.flashes:
            return None
        x, y, c, age = self.flashes[-1]
        return c, 0.6 * math.exp(-age * 6.0)
