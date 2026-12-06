"""Stormy Rain: cold dim grade, drifting storm clouds with lightning, layered rain streaks."""
import cv2
import numpy as np

from .core import Effect, fractal_noise, scratch

RAIN_BGR = np.array([1.0, 0.95, 0.9], np.float32)


class RainEffect(Effect):
    name = "Stormy Rain"
    duration = 3.0
    fade_in = 0.6
    fade_out = 1.0

    N = 650

    def __init__(self, w, h):
        super().__init__(w, h)
        self._build_clouds()
        self.flash = 0.0
        self.flash_t = 0.0
        self.next_flash = 0.0
        self.scroll = 0.0
        self._reset_drops(initial=True)
        self.on[:] = False

    # ------------------------------------------------------------------ setup
    def _build_clouds(self):
        ch = int(self.h * 0.45)
        self.pad = int(300 * self.s)
        cw = self.w + self.pad
        n1 = fractal_noise(ch, cw, self.rng, octaves=6, base=3)
        n2 = fractal_noise(ch, cw, self.rng, octaves=5, base=7)
        fall = np.linspace(1.0, 0.0, ch, dtype=np.float32)[:, None]
        billow = np.clip((n1 * 0.8 + n2 * 0.35 - 0.33) / 0.45, 0.0, 1.0)
        # Solid dark ceiling at the very top, billowy lumps hanging below it.
        dens = np.clip(billow * (fall ** 0.6) * 1.15 + fall ** 2.0 * 0.8, 0.0, 0.96)
        light = np.clip(n2 * 1.2 - 0.15, 0, 1) * (1.0 - fall * 0.4)
        dark = np.array([0.20, 0.18, 0.17], np.float32)
        lite = np.array([0.50, 0.47, 0.45], np.float32)
        rgb = dark + (lite - dark) * light[..., None]
        a3 = np.repeat(dens[..., None], 3, axis=2).astype(np.float32)
        self.cloud_a3 = a3
        self.cloud_pm = (rgb * a3).astype(np.float32)
        glow = np.clip(n1 - 0.3, 0, 1) * dens
        self.cloud_glow = np.repeat(glow[..., None], 3, axis=2).astype(np.float32)

    def _reset_drops(self, initial=False):
        n = self.N
        r = self.rng
        self.z = r.uniform(0.0, 1.0, n).astype(np.float32) ** 1.4      # more far drops than near ones
        self.x = r.uniform(-0.1 * self.w, 1.1 * self.w, n).astype(np.float32)
        self.y = r.uniform(-self.h, self.h, n).astype(np.float32) if initial else np.full(n, 2 * self.h, np.float32)
        self.speed = ((1000 + 1300 * self.z) * self.s * r.uniform(0.85, 1.15, n)).astype(np.float32)
        self.length = ((18 + 70 * self.z) * self.s).astype(np.float32)
        self.on = np.ones(n, bool)

    # ------------------------------------------------------------------ lifecycle
    def on_trigger(self):
        if not self.on.any():
            self._reset_drops(initial=False)
            # Start above the screen, staggered, so the shower arrives over ~0.5 s.
            self.y[:] = self.rng.uniform(-1.2 * self.h, -10, self.N)
        self.on[:] = True
        self.next_flash = self.t + self.rng.uniform(1.0, 1.8)

    def step(self, dt):
        self.scroll += 16 * self.s * dt
        self.y += self.speed * dt
        self.x += self.speed * dt * 0.12
        out = self.y - self.length > self.h
        if out.any():
            if self.emitting:
                k = int(out.sum())
                self.y[out] = self.rng.uniform(-0.3 * self.h, -10, k)
                self.x[out] = self.rng.uniform(-0.2 * self.w, 1.0 * self.w, k)
            else:
                self.on[out] = False
        # Lightning: a double flicker every few seconds while the storm is on.
        if self.emitting and self.t >= self.next_flash:
            self.flash_t = 0.0
            self.next_flash = self.t + self.rng.uniform(2.2, 4.0)
            self.flash = 1.0
        if self.flash > 0:
            self.flash_t += dt
            ft = self.flash_t
            second = 0.75 * np.exp(-(ft - 0.16) * 7.0) if ft > 0.16 else 0.0
            self.flash = float(np.exp(-ft * 10.0) + second) if ft < 1.0 else 0.0

    def busy(self):
        return bool(self.on.any())

    # ------------------------------------------------------------------ render
    def grade(self, img):
        k = self.level
        if k <= 0:
            return
        gray = scratch("rain_gray", img.shape[:2])
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY, dst=gray)
        g3 = scratch("rain_g3", img.shape)
        cv2.merge([gray, gray, gray], g3)
        cv2.addWeighted(img, 1.0 - 0.5 * k, g3, 0.5 * k, 0.0, dst=img)
        f = 1.0 - 0.30 * k + 0.22 * self.flash * k
        cv2.multiply(img, (f * (1.0 + 0.08 * k), f * (1.0 - 0.02 * k), f * (1.0 - 0.14 * k), 0.0), dst=img)

    def draw_back(self, bg):
        k = self.level
        if k > 0:
            ch = self.cloud_a3.shape[0]
            ox = int(self.scroll) % self.pad
            sl = (slice(None), slice(ox, ox + self.w))
            roi = bg[:ch]
            covered = cv2.multiply(roi, self.cloud_a3[sl], scale=k)
            cv2.subtract(roi, covered, dst=roi)
            cv2.scaleAdd(self.cloud_pm[sl], k, roi, dst=roi)
            if self.flash > 0.02:
                cv2.scaleAdd(self.cloud_glow[sl], 1.3 * self.flash * k, roi, dst=roi)
        self._draw_drops(bg, "rain_back", self.z < 0.4)

    def draw_front(self, img):
        self._draw_drops(img, "rain_front", self.z >= 0.4)

    def _draw_drops(self, canvas, buf_name, sel):
        sel = sel & self.on & (self.y > -self.length) & (self.y - self.length < self.h)
        sel[int(self.N * self.density):] = False
        if not sel.any():
            return
        layer = scratch(buf_name, canvas.shape)
        layer.fill(0)
        z = self.z[sel]
        x0, y0, ln = self.x[sel], self.y[sel], self.length[sel]
        x1, y1 = x0 - ln * 0.12, y0 - ln
        bins = np.minimum((z * 5).astype(int), 4)
        for b in range(5):
            m = bins == b
            if not m.any():
                continue
            segs = np.stack([np.stack([x0[m], y0[m]], 1), np.stack([x1[m], y1[m]], 1)], 1)
            segs = np.round(segs * 16).astype(np.int32)
            col = tuple(float(c) for c in RAIN_BGR * (0.10 + 0.07 * b))
            cv2.polylines(layer, list(segs), False, col, 1 if b < 4 else 2, cv2.LINE_AA, shift=4)
        # A touch of blur turns hard lines into motion-blurred streaks.
        cv2.GaussianBlur(layer, (3, 3), 0, dst=layer)
        gain = max(self.level, 0.5) if self.alive else 0.0
        cv2.scaleAdd(layer, gain * 1.6, canvas, dst=canvas)
