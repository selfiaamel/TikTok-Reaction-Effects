"""Shared building blocks for every effect: easing, lifecycle, light and sprite blending.

All rendering happens on float32 BGR images in the 0..1 range, so additive light
can go above 1 before the final conversion back to uint8.
"""
import math

import cv2
import numpy as np


# --------------------------------------------------------------------------- easing

def clamp01(x):
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def smoothstep(t):
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t):
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t, overshoot=1.70158):
    t = clamp01(t) - 1.0
    return 1.0 + (overshoot + 1.0) * t ** 3 + overshoot * t ** 2


# --------------------------------------------------------------------------- lifecycle

class Effect:
    """Base class. An effect emits for `duration` seconds, then fades out over `fade_out`.

    `level` is the 0..1 envelope used for colour grading and global opacity, so nothing
    pops in or out abruptly. Particle effects stay alive until their last particle is gone.
    """

    name = "effect"
    duration = 4.0
    fade_in = 0.35
    fade_out = 0.9

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.s = h / 720.0          # resolution scale, tuned at 720p
        self.t = 0.0
        self.alive = False
        self.anchor = (w * 0.5, h * 0.5)
        self.anchor_target = None
        self.density = 1.0          # particle budget, lowered by EffectManager when effects stack
        self.rng = np.random.default_rng()

    # -- control
    def trigger(self, anchor=None):
        if anchor is not None:
            self.anchor = (float(anchor[0]), float(anchor[1]))
            self.anchor_target = None
        if self.alive and self.t < self.duration + self.fade_out:
            # Re-triggered while running: keep the current brightness, extend the show.
            self.t = min(self.t, self.fade_in) if self.level >= 0.999 else self.fade_in * self.level
        else:
            self.t = 0.0
        self.alive = True
        self.on_trigger()

    def follow(self, anchor):
        """Move the effect's anchor toward a tracked point (smoothed in update)."""
        self.anchor_target = (float(anchor[0]), float(anchor[1]))

    def update(self, dt):
        if not self.alive:
            return
        if self.anchor_target is not None:
            k = 1.0 - math.exp(-dt * 9.0)          # critically-damped-ish follow, no jitter
            ax, ay = self.anchor
            tx, ty = self.anchor_target
            self.anchor = (ax + (tx - ax) * k, ay + (ty - ay) * k)
        self.t += dt
        self.step(dt)
        if self.t > self.duration + self.fade_out and not self.busy():
            self.alive = False
            self.on_finish()

    # -- envelope
    @property
    def emitting(self):
        return self.alive and self.t < self.duration

    @property
    def level(self):
        t = self.t
        if t < self.fade_in:
            return smoothstep(t / self.fade_in)
        if t < self.duration:
            return 1.0
        return 1.0 - smoothstep((t - self.duration) / self.fade_out)

    # -- hooks for subclasses
    def on_trigger(self):
        pass

    def on_finish(self):
        pass

    def step(self, dt):
        pass

    def busy(self):
        """True while particles are still on screen after emission stopped."""
        return False

    def grade(self, img):
        """Colour grade applied to the whole frame (person and background)."""

    def draw_back(self, bg):
        """Draw behind the person."""

    def draw_front(self, img):
        """Draw in front of the person."""

    def rim(self):
        """(BGR colour, strength) of light this effect throws on the person's edges, or None."""
        return None


# --------------------------------------------------------------------------- buffers
# Allocating a fresh 720p float image costs ~1-2 ms (page faults), far more than the
# maths on it, so scratch images are cached by name + shape and reused every frame.
_BUFS = {}


def scratch(name, shape, dtype=np.float32):
    key = (name, shape, dtype)
    b = _BUFS.get(key)
    if b is None:
        b = np.empty(shape, dtype)
        _BUFS[key] = b
    return b


# --------------------------------------------------------------------------- light

def add_light(canvas, layer, gain=1.0, bloom=1.0, wide=1.0):
    """Additively blend an emissive layer onto canvas with a two-level bloom.

    `layer` may be smaller than canvas (half resolution is typical); it is upscaled.
    """
    H, W = canvas.shape[:2]
    h, w = layer.shape[:2]
    qs = (max(1, w // 4), max(1, h // 4))
    ss = (max(1, w // 16), max(1, h // 16))
    a = scratch("light_a", (qs[1], qs[0], 3))
    b = scratch("light_b", (ss[1], ss[0], 3))
    bu = scratch("light_bu", (qs[1], qs[0], 3))
    cv2.resize(layer, qs, dst=a, interpolation=cv2.INTER_AREA)
    cv2.GaussianBlur(a, (0, 0), 1.6, dst=a)
    cv2.resize(a, ss, dst=b, interpolation=cv2.INTER_AREA)
    cv2.GaussianBlur(b, (0, 0), 2.0, dst=b)
    cv2.resize(b, qs, dst=bu, interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(a, 0.9 * bloom, bu, 1.4 * bloom * wide, 0.0, dst=a)
    tot = scratch("light_tot", (h, w, 3))
    cv2.resize(a, (w, h), dst=tot, interpolation=cv2.INTER_LINEAR)
    cv2.scaleAdd(layer, gain, tot, dst=tot)
    if (h, w) != (H, W):
        full = scratch("light_full", (H, W, 3))
        cv2.resize(tot, (W, H), dst=full, interpolation=cv2.INTER_LINEAR)
        tot = full
    cv2.add(canvas, tot, dst=canvas)


def splat(buf, xs, ys, colors):
    """Bilinear point splat (sub-pixel, so moving sparks don't shimmer). colors: (N,3).

    Uses np.bincount on the flattened buffer: one pass per channel, much faster than np.add.at.
    """
    h, w = buf.shape[:2]
    if len(xs) == 0:
        return
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    idx, wts = [], []
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xx, yy = x0 + dx, y0 + dy
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        idx.append((yy * w + xx)[ok])
        wts.append((wgt[ok, None] * colors[ok]))
    idx = np.concatenate(idx)
    if idx.size == 0:
        return
    wts = np.concatenate(wts)
    flat = buf.reshape(-1, 3)
    lo, hi = int(idx.min()), int(idx.max()) + 1
    sub = idx - lo
    for c in range(3):
        flat[lo:hi, c] += np.bincount(sub, wts[:, c], minlength=hi - lo).astype(np.float32)


def radial_blob(size, sharpness=2.2):
    """Soft round falloff, 1 at centre, 0 at the edge. float32 (size, size)."""
    r = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    d2 = r[None, :] ** 2 + r[:, None] ** 2
    return np.clip(np.exp(-d2 * sharpness * 2.0) - math.exp(-sharpness * 2.0), 0, None).astype(np.float32)


def add_blob(canvas, blob, cx, cy, color, gain):
    """Additively place a grey blob tinted by color at (cx, cy). Keep blobs small (flares)."""
    pm = cv2.merge([blob * float(color[0] * gain), blob * float(color[1] * gain), blob * float(color[2] * gain)])
    _blit_add(canvas, pm, cx, cy)


# --------------------------------------------------------------------------- sprites

def _clip_rect(canvas, sh, sw, cx, cy):
    H, W = canvas.shape[:2]
    x0 = int(round(cx - sw / 2.0))
    y0 = int(round(cy - sh / 2.0))
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x0 + sw, W), min(y0 + sh, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return (slice(cy0, cy1), slice(cx0, cx1)), (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))


def _blit_add(canvas, pm, cx, cy, gain=1.0):
    r = _clip_rect(canvas, pm.shape[0], pm.shape[1], cx, cy)
    if r is None:
        return
    dst, src = r
    roi = canvas[dst]
    if gain == 1.0:
        cv2.add(roi, pm[src], dst=roi)
    else:
        cv2.scaleAdd(pm[src], gain, roi, dst=roi)


def blit(canvas, sprite, cx, cy, opacity=1.0):
    """Alpha-composite a premultiplied sprite (pm, alpha3) centred at (cx, cy), in place."""
    pm, a3 = sprite
    if opacity <= 0.0:
        return
    r = _clip_rect(canvas, a3.shape[0], a3.shape[1], cx, cy)
    if r is None:
        return
    dst, src = r
    roi = canvas[dst]
    covered = cv2.multiply(roi, a3[src], scale=min(opacity, 1.0))
    cv2.subtract(roi, covered, dst=roi)
    if opacity >= 0.999:
        cv2.add(roi, pm[src], dst=roi)
    else:
        cv2.scaleAdd(pm[src], opacity, roi, dst=roi)


def blit_add(canvas, sprite, cx, cy, gain=1.0):
    """Additive version of blit (for glows)."""
    if gain > 0.0:
        _blit_add(canvas, sprite[0], cx, cy, gain)


class SpriteBank:
    """Caches resized + rotated copies of a high-res premultiplied RGBA sprite.

    Sizes are quantised on a log scale (~4% steps) and angles to `angle_step` degrees, so a
    modest cache serves hundreds of particles. A mip chain keeps cache misses cheap.
    """

    STEP = math.log(1.04)

    def __init__(self, rgba_pm, angle_step=4):
        base = rgba_pm.astype(np.float32)
        self.aspect = base.shape[1] / base.shape[0]
        self.mips = [base]
        while self.mips[-1].shape[0] > 48:
            m = self.mips[-1]
            self.mips.append(cv2.resize(m, (max(1, m.shape[1] // 2), max(1, m.shape[0] // 2)),
                                        interpolation=cv2.INTER_AREA))
        self.angle_step = angle_step
        self.cache = {}

    def get(self, size, angle=0.0):
        """size = sprite height in px."""
        q = int(round(math.log(max(size, 4.0)) / self.STEP))
        aq = int(round(angle / self.angle_step)) * self.angle_step if self.angle_step else 0
        key = (q, aq)
        hit = self.cache.get(key)
        if hit is None:
            hit = self._build(max(4, int(round(math.exp(q * self.STEP)))), aq)
            if len(self.cache) > 800:
                self.cache.clear()
            self.cache[key] = hit
        return hit

    def _build(self, size, angle):
        src = self.mips[0]
        for m in self.mips:
            if m.shape[0] >= size:
                src = m
        w = max(2, int(round(size * self.aspect)))
        img = cv2.resize(src, (w, size), interpolation=cv2.INTER_AREA)
        if angle:
            d = int(math.ceil(math.hypot(w, size))) + 2
            pad = np.zeros((d, d, 4), np.float32)
            oy, ox = (d - size) // 2, (d - w) // 2
            pad[oy:oy + size, ox:ox + w] = img
            m = cv2.getRotationMatrix2D((d / 2.0, d / 2.0), angle, 1.0)
            img = cv2.warpAffine(pad, m, (d, d), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Trim fully transparent borders (symmetrically, so the sprite stays centred):
        # blit cost is proportional to area, and rotated/glow sprites are mostly padding.
        solid = img[..., 3] > 0.008
        rows, cols = np.nonzero(solid.any(1))[0], np.nonzero(solid.any(0))[0]
        if rows.size and cols.size:
            my = min(rows[0], img.shape[0] - 1 - rows[-1])
            mx = min(cols[0], img.shape[1] - 1 - cols[-1])
            img = img[my:img.shape[0] - my, mx:img.shape[1] - mx]
        pm = np.ascontiguousarray(img[..., :3])
        a = np.clip(img[..., 3], 0.0, 1.0)
        return pm, cv2.merge([a, a, a])


# --------------------------------------------------------------------------- noise

def fractal_noise(h, w, rng, octaves=5, base=4, persistence=0.55, wrap_x=False):
    """Smooth value noise in 0..1, float32 (h, w). wrap_x makes it tile horizontally."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh = max(2, int(base * (2 ** o) * h / max(h, w)) + 2)
        gw = max(2, int(base * (2 ** o) * w / max(h, w)) + 2)
        grid = rng.random((gh, gw)).astype(np.float32)
        if wrap_x:
            grid[:, -1] = grid[:, 0]
        layer = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        out += layer * amp
        total += amp
        amp *= persistence
    out /= total
    lo, hi = out.min(), out.max()
    return (out - lo) / max(hi - lo, 1e-6)
