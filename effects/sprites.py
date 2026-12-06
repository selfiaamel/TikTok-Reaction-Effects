"""Procedurally rendered sprites (hearts, balloons, thumbs bubbles).

Each sprite is drawn once at high resolution with fake 3D lighting, then cached at
display sizes by SpriteBank. Output format: premultiplied float32 RGBA (BGR order).
"""
import math

import cv2
import numpy as np

LIGHT = np.array([-0.45, -0.62, 0.64], np.float32)
LIGHT /= np.linalg.norm(LIGHT)


def _mask_from_poly(shape, pts, ss=1):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def pillow_normals(mask, puff_px):
    """Normals of a 'pillow' surface inflated from a 2D mask (round profile near edges)."""
    m8 = (mask > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    x = np.clip(d / puff_px, 0.0, 1.0)
    hgt = np.sqrt(np.clip(1.0 - (1.0 - x) ** 2, 0.0, 1.0)) * puff_px
    hgt = cv2.GaussianBlur(hgt, (0, 0), max(1.0, puff_px * 0.22))
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    nz = np.ones_like(gx)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    return -gx * inv, -gy * inv, nz * inv


def ellipsoid_normals(shape, cx, cy, rx, ry):
    """Normals of an ellipsoid seen head-on (smooth, no medial-axis creases)."""
    h, w = shape
    xs = (np.arange(w, dtype=np.float32) - cx) / rx
    ys = (np.arange(h, dtype=np.float32) - cy) / ry
    nx = np.broadcast_to(xs[None, :], (h, w))
    ny = np.broadcast_to(ys[:, None], (h, w))
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    return nx * inv, ny * inv, nz * inv


def shade(n, shininess=40.0):
    nx, ny, nz = n
    diff = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)
    hv = LIGHT + np.array([0, 0, 1], np.float32)
    hv /= np.linalg.norm(hv)
    spec = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0.0, 1.0) ** shininess
    fres = (1.0 - nz) ** 2
    return diff, spec, fres


def _rgb(r, g, b):
    """Return BGR float colour from 0..255 RGB."""
    return np.array([b, g, r], np.float32) / 255.0


def _over(dst_pm, dst_a, src_pm, src_a):
    dst_pm = src_pm + dst_pm * (1.0 - src_a)
    dst_a = src_a + dst_a * (1.0 - src_a)
    return dst_pm, dst_a


def _pack(pm, a):
    return np.dstack([pm, a]).astype(np.float32)


# --------------------------------------------------------------------------- heart

def heart_points(cx, cy, scale, n=240):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([cx + x * scale, cy + (y - 2.5) * scale], 1)


def make_heart(color_rgb=(235, 25, 60), size=384):
    """Glossy 3D heart. Returns (sprite_rgba_pm, glow_rgba_pm)."""
    S = size
    pts = heart_points(S / 2, S / 2, S / 36.0)
    mask = _mask_from_poly((S, S), pts)
    n = pillow_normals(mask, S * 0.22)
    diff, spec, fres = shade(n, 45.0)
    base = _rgb(*color_rgb)
    deep = base * 0.45
    col = deep[None, None] + (base - deep)[None, None] * (0.25 + 0.9 * diff)[..., None]
    col += (spec * 1.1)[..., None]
    soft = shade(n, 6.0)[1]
    col += (soft * 0.12)[..., None]
    col += (fres * 0.25)[..., None] * (base * 0.6 + 0.4)
    a = mask[..., None]
    sprite = _pack(np.clip(col, 0, 1.5) * a, a)

    # Glow: blurred silhouette on a bigger canvas so the halo is not clipped.
    G = int(S * 1.6)
    gpts = heart_points(G / 2, G / 2, S / 36.0)
    gm = _mask_from_poly((G, G), gpts)
    gm = cv2.GaussianBlur(gm, (0, 0), S * 0.09)
    gcol = (base * 0.7 + np.array([0.25, 0.2, 0.3], np.float32))
    glow = _pack(gm[..., None] * gcol, gm[..., None])
    return sprite, glow


# --------------------------------------------------------------------------- balloon

BALLOON_COLORS = [
    (235, 40, 55), (255, 196, 30), (35, 120, 255), (255, 100, 175),
    (50, 195, 95), (150, 80, 235), (255, 125, 25), (30, 200, 225),
]


def make_balloon(color_rgb, height=420):
    """Glossy latex balloon with knot. Returns (sprite_rgba_pm, knot_offset_y_ratio).

    knot_offset_y_ratio * sprite_height = distance from sprite centre to the knot tip.
    """
    H = height
    W = int(H * 0.78)
    rx, ry = W * 0.44, H * 0.40
    cx, cy = W / 2, H * 0.44
    th = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    s = np.sin(th)
    x = cx + rx * np.cos(th) * (1.0 - 0.13 * np.clip(s, 0, None))
    y = cy + ry * s
    body = _mask_from_poly((H, W), np.stack([x, y], 1))
    tip = cy + ry
    knot = np.array([[cx, tip - 4], [cx - H * 0.035, tip + H * 0.055],
                     [cx + H * 0.035, tip + H * 0.055]], np.float32)
    knot_m = _mask_from_poly((H, W), knot)

    n = ellipsoid_normals((H, W), cx, cy, rx * 1.02, ry * 1.02)
    diff, spec, fres = shade(n, 28.0)
    broad = shade(n, 3.0)[1]
    base = _rgb(*color_rgb)
    col = base[None, None] * (0.32 + 0.78 * diff)[..., None]
    col += (fres * 0.35)[..., None] * base               # latex translucency at the rim
    col += (spec * 1.15)[..., None] + (broad * 0.10)[..., None]
    # Secondary small highlight (window reflection) for the glossy look.
    hl = np.zeros((H, W), np.float32)
    cv2.ellipse(hl, (int(cx - rx * 0.38), int(cy - ry * 0.45)), (int(rx * 0.10), int(ry * 0.20)),
                -30, 0, 360, 1.0, -1, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), rx * 0.04) * body
    col += (hl * 0.55)[..., None]

    kcol = base * 0.55
    a = np.clip(body + knot_m, 0, 1)[..., None]
    col = col * body[..., None] + kcol[None, None] * (knot_m * (1 - body))[..., None]
    sprite = _pack(np.clip(col, 0, 1.6), a)
    knot_ratio = (tip + H * 0.05 - H / 2) / H
    return sprite, knot_ratio


# --------------------------------------------------------------------------- thumbs

def _capsule(img, p0, p1, r, val=1.0):
    p0 = tuple(int(round(v * 16)) for v in p0)
    p1 = tuple(int(round(v * 16)) for v in p1)
    cv2.line(img, p0, p1, val, int(round(2 * r)), cv2.LINE_AA, shift=4)
    cv2.circle(img, p0, int(round(r * 16)), val, -1, cv2.LINE_AA, shift=4)
    cv2.circle(img, p1, int(round(r * 16)), val, -1, cv2.LINE_AA, shift=4)


def _rrect(img, x0, y0, x1, y1, r, val=1.0):
    _capsule(img, (x0 + r, y0 + r), (x1 - r, y0 + r), r, val)
    _capsule(img, (x0 + r, y1 - r), (x1 - r, y1 - r), r, val)
    cv2.rectangle(img, (int(x0), int(y0 + r)), (int(x1), int(y1 - r)), val, -1, cv2.LINE_AA)


def thumb_glyph(S, box, up=True):
    """White 'like' hand glyph mask inside box=(x0, y0, size) on an SxS canvas."""
    x0, y0, bs = box
    u = bs / 100.0
    P = lambda x, y: (x0 + x * u, y0 + y * u)
    m = np.zeros((S, S), np.float32)
    _rrect(m, *P(12, 47), *P(26, 88), 2.5 * u)              # cuff
    _rrect(m, *P(31, 45), *P(60, 88), 6 * u)                # palm
    for fy in (50.5, 61, 71.5, 82):                        # curled fingers
        _capsule(m, P(48, fy), P(80, fy), 5.6 * u)
    _capsule(m, P(39, 52), P(49, 17), 9.5 * u)              # thumb
    m = np.clip(m, 0, 1)
    groove = np.zeros_like(m)
    for gy in (55.8, 66.3, 76.8):
        cv2.line(groove, tuple(int(v * 16) for v in P(62, gy)), tuple(int(v * 16) for v in P(86, gy)),
                 1.0, max(1, int(1.6 * u)), cv2.LINE_AA, shift=4)
    cv2.line(groove, tuple(int(v * 16) for v in P(28.5, 49)), tuple(int(v * 16) for v in P(28.5, 87)),
             1.0, max(1, int(1.6 * u)), cv2.LINE_AA, shift=4)
    m = m * (1.0 - 0.85 * groove)
    if not up:
        cx, cy = x0 + bs / 2, y0 + bs / 2
        rot = cv2.getRotationMatrix2D((cx, cy), 180, 1.0)
        m = cv2.warpAffine(m, rot, (S, S), flags=cv2.INTER_LINEAR)
    return m


def make_thumb_bubble(up=True, size=384):
    """Round glossy bubble with a white thumbs-up / thumbs-down glyph and soft drop shadow."""
    S = size
    r = S * 0.38
    cx, cy = S / 2, S * 0.47
    bubble = np.zeros((S, S), np.float32)
    cv2.circle(bubble, (int(cx * 16), int(cy * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, shift=4)
    base = _rgb(10, 132, 255) if up else _rgb(255, 69, 58)

    n = ellipsoid_normals((S, S), cx, cy, r * 1.25, r * 1.25)
    diff, spec, fres = shade(n, 55.0)
    col = base[None, None] * (0.55 + 0.6 * diff)[..., None]
    # Vertical gradient: lighter top, deeper bottom.
    yy = np.linspace(-1, 1, S, dtype=np.float32)[:, None, None]
    col *= 1.08 - 0.18 * (yy + 1) / 2
    col += (spec * 0.45)[..., None] + (fres * 0.25)[..., None]

    gbs = r * 1.32
    glyph = thumb_glyph(S, (cx - gbs / 2, cy - gbs / 2 + (2 if up else -2), gbs), up)
    gshadow = cv2.GaussianBlur(np.roll(glyph, (int(S * 0.012), int(S * 0.006)), (0, 1)), (0, 0), S * 0.012)
    col *= (1.0 - 0.35 * gshadow * bubble)[..., None]
    gn = pillow_normals(glyph, S * 0.03)
    gd, gs, _ = shade(gn, 30.0)
    gcol = np.ones((S, S, 3), np.float32) * (0.86 + 0.16 * gd)[..., None] + (gs * 0.25)[..., None]
    col = col * (1 - glyph[..., None]) + gcol * glyph[..., None]

    # Thin bright rim to separate the bubble from busy backgrounds.
    ring = np.zeros((S, S), np.float32)
    cv2.circle(ring, (int(cx * 16), int(cy * 16)), int((r - S * 0.006) * 16), 1.0,
               max(1, int(S * 0.008)), cv2.LINE_AA, shift=4)
    col = col * (1 - 0.35 * ring[..., None]) + 0.35 * ring[..., None]

    a = bubble[..., None]
    pm, alpha = col * a, a
    sh = cv2.GaussianBlur(np.roll(bubble, int(S * 0.035), 0), (0, 0), S * 0.03)[..., None] * 0.45
    out_pm, out_a = _over(np.zeros_like(pm), sh, pm, alpha)
    return _pack(np.clip(out_pm, 0, 1.4), out_a)
