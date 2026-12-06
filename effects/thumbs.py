"""Like / Dislike: a glossy thumbs bubble pops up near the hand with a bounce, sparkles, then fades."""
import math

import cv2
import numpy as np

from .core import Effect, SpriteBank, add_light, blit, ease_out_back, ease_out_cubic
from .sprites import make_thumb_bubble


class ThumbEffect(Effect):
    duration = 1.9
    fade_in = 0.05
    fade_out = 0.45
    up = True

    def __init__(self, w, h):
        super().__init__(w, h)
        self.anchor = (w * 0.5, h * 0.42)
        self.bank = SpriteBank(make_thumb_bubble(self.up, 384), angle_step=2)
        self.spark = np.zeros((h // 2, w // 2, 3), np.float32)
        self.color = np.array([1.0, 0.62, 0.15], np.float32) if self.up else np.array([0.3, 0.35, 1.0], np.float32)

    def on_trigger(self):
        r = self.rng
        n = 14
        th = np.linspace(0, 2 * math.pi, n, endpoint=False) + r.uniform(-0.2, 0.2, n)
        self.sp_dir = np.stack([np.cos(th), np.sin(th)], 1)
        self.sp_speed = r.uniform(0.8, 1.3, n)

    def _pose(self):
        t = self.t
        size = 235 * self.s
        scale = ease_out_back(t / 0.42, 2.6)
        rise = 32 * self.s * ease_out_cubic(t / 2.0)
        wobble = 14.0 * math.sin(t * 13.0) * math.exp(-t * 4.5) * (1 if self.up else -1)
        x, y = self.anchor
        return x, y - rise, size * max(scale, 0.02), wobble

    def draw_front(self, img):
        k = self.level
        if k <= 0:
            return
        x, y, size, ang = self._pose()
        # Sparkle ring that shoots out as the bubble pops.
        t = self.t
        if t < 0.7:
            self.spark.fill(0)
            d = (80 + 190 * ease_out_cubic(t / 0.6)) * self.s
            fade = (1.0 - t / 0.7) ** 1.5
            px = (x + self.sp_dir[:, 0] * d * self.sp_speed) * 0.5
            py = (y + self.sp_dir[:, 1] * d * self.sp_speed) * 0.5
            col = tuple(float(c) for c in (self.color * 0.5 + 0.5) * (1.4 * fade))
            rad = max(1, int(4 * self.s * (1.0 - 0.5 * t)))
            for X, Y in zip(px, py):
                cv2.circle(self.spark, (int(X * 16), int(Y * 16)), rad * 16, col, -1, cv2.LINE_AA, shift=4)
            add_light(img, self.spark, gain=1.0, bloom=1.8, wide=0.5)
        blit(img, self.bank.get(size, ang), x, y, k)


class ThumbsUpEffect(ThumbEffect):
    name = "Like"
    up = True


class ThumbsDownEffect(ThumbEffect):
    name = "Dislike"
    up = False
