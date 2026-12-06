"""Love: glossy hearts with a soft glow rising and swaying from between the hands."""
import math

import cv2

from .core import Effect, SpriteBank, blit, blit_add, ease_out_back, smoothstep
from .sprites import make_heart


class HeartsEffect(Effect):
    name = "Love"
    duration = 3.2
    fade_in = 0.25
    fade_out = 0.8
    rate = 14.0          # hearts per second

    def __init__(self, w, h):
        super().__init__(w, h)
        self.anchor = (w * 0.5, h * 0.58)
        red, red_glow = make_heart((235, 22, 55), 384)
        pink, pink_glow = make_heart((255, 80, 140), 384)
        self.banks = [(SpriteBank(red), SpriteBank(red_glow, angle_step=0)),
                      (SpriteBank(pink), SpriteBank(pink_glow, angle_step=0))]
        self.p = []          # list of dicts; few dozen at most, readability over vectorisation
        self.acc = 0.0

    def on_trigger(self):
        # Opening burst so the effect reads instantly.
        for _ in range(int(round(8 * self.density))):
            self._spawn(burst=True)

    def _spawn(self, burst=False):
        r = self.rng
        s = self.s
        ax, ay = self.anchor
        z = r.uniform(0.35, 1.0)
        ang = r.uniform(-1.0, 1.0) * (1.25 if burst else 0.85)
        speed = r.uniform(220, 380) * s * (0.6 + 0.6 * z)
        self.p.append(dict(
            x=ax + r.normal(0, 30 * s), y=ay + r.normal(0, 14 * s),
            vx=math.sin(ang) * speed * 1.1, vy=-math.cos(ang) * speed,
            z=z, size=(34 + 92 * z) * s, age=0.0, life=r.uniform(2.4, 3.4),
            ph=r.uniform(0, 6.28), freq=r.uniform(1.1, 2.0), amp=r.uniform(14, 34) * s,
            bank=0 if r.random() < 0.8 else 1,
        ))

    def step(self, dt):
        if self.emitting:
            self.acc += self.rate * self.density * dt
            while self.acc >= 1.0:
                self.acc -= 1.0
                self._spawn()
        keep = []
        for q in self.p:
            q["age"] += dt
            q["vx"] *= math.exp(-0.9 * dt)
            q["vy"] = q["vy"] * math.exp(-0.35 * dt) - 25 * self.s * dt   # slow buoyant drift
            q["x"] += q["vx"] * dt
            q["y"] += q["vy"] * dt
            if q["age"] < q["life"] and q["y"] > -q["size"]:
                keep.append(q)
        self.p = keep

    def busy(self):
        return bool(self.p)

    def grade(self, img):
        k = self.level * 0.07
        if k > 0:
            cv2.multiply(img, (1.0 - k * 0.3, 1.0 - k * 0.6, 1.0, 0.0), dst=img)
            cv2.add(img, (k * 0.35, k * 0.15, k * 0.5, 0.0), dst=img)

    def draw_front(self, img):
        for q in sorted(self.p, key=lambda q: q["z"]):
            a = q["age"]
            sway = math.sin(q["ph"] + a * q["freq"] * 6.28)
            x = q["x"] + sway * q["amp"]
            y = q["y"]
            pop = ease_out_back(a / 0.35, 2.2)
            fade = 1.0 - smoothstep((a - (q["life"] - 0.7)) / 0.7)
            size = q["size"] * max(pop, 0.02) * (1.0 + 0.12 * a)
            angle = -sway * 16.0
            spr, glow = self.banks[q["bank"]]
            blit_add(img, glow.get(size * 1.6, angle), x, y, 0.33 * fade)
            blit(img, spr.get(size, angle), x, y, fade)
