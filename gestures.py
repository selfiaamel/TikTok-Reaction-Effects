"""Hand tracking (MediaPipe Tasks HandLandmarker, 2 hands per person) and gesture classification.

Tracking runs on its own thread so the render loop never waits for it. Classification is
pure geometry on the 21 landmarks: distances are divided by the palm size and angles are
rotation-free, so it works at any distance from the camera and with tilted hands.
A single hand's pose never depends on handedness (labels flip when the image is mirrored);
handedness is only used to tell whether two hands can belong to the same person.
"""
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from models import ensure_model

WRIST = 0
THUMB = (1, 2, 3, 4)                 # cmc, mcp, ip, tip
FINGERS = {
    "index": (5, 6, 7, 8),           # mcp, pip, dip, tip
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
EXT, HALF, CURL = "ext", "half", "curl"

# Two hands making the same pose -> effect; one hand -> effect.
DOUBLE = {"thumb_up": "fireworks", "thumb_down": "rain", "peace": "confetti", "rock": "lasers"}
SINGLE = {"thumb_up": "thumbs_up", "thumb_down": "thumbs_down", "peace": "balloons"}

POSE_LABEL = {"thumb_up": "thumb up", "thumb_down": "thumb down", "peace": "peace",
              "rock": "rock", None: "-"}


# --------------------------------------------------------------------------- geometry

def _angle(a, b, c):
    """Angle at b in degrees (180 = straight)."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def _d(a, b):
    return float(np.linalg.norm(a - b))


def palm_size(p):
    """Wrist to middle-finger knuckle: stable reference length for one hand."""
    return max(_d(p[WRIST], p[9]), 1.0)


def finger_state(p, name):
    mcp, pip, _, tip = (p[i] for i in FINGERS[name])
    reach = _d(p[WRIST], tip) / max(_d(p[WRIST], mcp), 1e-6)   # ~2 straight, ~1 curled
    bend = _angle(mcp, pip, tip)
    if reach > 1.5 and bend > 140:
        return EXT
    if reach < 1.3 or bend < 105:
        return CURL
    return HALF


def thumb_state(p):
    """Returns (extended, unit direction from thumb knuckle to tip)."""
    cmc, mcp, ip, tip = (p[i] for i in THUMB)
    palm = palm_size(p)
    straight = _angle(mcp, ip, tip) > 140 and _angle(cmc, mcp, ip) > 135
    away = _d(tip, p[5]) > 0.55 * palm and _d(tip, p[9]) > 0.75 * palm
    v = tip - mcp
    n = np.linalg.norm(v)
    return bool(straight and away), (v / n if n > 1e-6 else np.zeros(2, np.float32))


def classify_hand(p):
    """p: (21, 2) landmarks in pixels. Returns (pose or None, finger states)."""
    st = {f: finger_state(p, f) for f in FINGERS}
    thumb_ext, tdir = thumb_state(p)
    palm = palm_size(p)
    curled = sum(st[f] == CURL for f in FINGERS)
    none_ext = all(st[f] != EXT for f in FINGERS)

    if thumb_ext and none_ext and curled >= 3:
        # Thumb tip clearly beyond the knuckles and wrist (curled fingertips may poke out
        # when the fist is tilted, so they are not part of the test).
        base = p[[WRIST, 5, 9, 13, 17], 1]
        if tdir[1] < -0.6 and p[4, 1] < base.min() - 0.15 * palm:
            return "thumb_up", st
        if tdir[1] > 0.6 and p[4, 1] > base.max() + 0.15 * palm:
            return "thumb_down", st

    if st["index"] == EXT and st["pinky"] == EXT and st["middle"] == CURL and st["ring"] != EXT:
        return "rock", st

    if (st["index"] == EXT and st["middle"] == EXT and st["ring"] != EXT and st["pinky"] != EXT
            and (st["ring"] == CURL or st["pinky"] == CURL)
            and _d(p[8], p[12]) > 0.22 * palm):
        return "peace", st

    return None, st


def is_heart(a, b):
    """Two hands forming a heart: index tips touch on top, thumb tips touch below."""
    palm = (palm_size(a) + palm_size(b)) * 0.5
    if _d(a[8], b[8]) > 0.55 * palm or _d(a[4], b[4]) > 0.55 * palm:
        return False
    top = (a[8] + b[8]) * 0.5
    bottom = (a[4] + b[4]) * 0.5
    side_by_side = abs(a[WRIST, 0] - b[WRIST, 0]) > 0.7 * palm
    return bool(bottom[1] - top[1] > 0.45 * palm and side_by_side)


# --------------------------------------------------------------------------- recognition

@dataclass
class Gesture:
    key: str                         # effect key to trigger (see effects.EFFECT_KEYS)
    pos: tuple                       # centre of the hand(s) making it, used to tell people apart
    anchor: tuple = None             # where the effect should appear (px), for hearts / thumbs
    single: bool = False             # one-hand gesture (held a bit longer before firing)


@dataclass
class Recognition:
    gestures: list = field(default_factory=list)   # one per person gesturing
    poses: list = field(default_factory=list)      # per-hand pose, for the debug overlay


def same_person(a, b, side_a=None, side_b=None):
    """Could these two hands belong to one person? Geometry heuristic, not identity."""
    pa, pb = palm_size(a), palm_size(b)
    if max(pa, pb) / min(pa, pb) > 1.55:                 # one much nearer the camera
        return False
    palm = (pa + pb) * 0.5
    dx, dy = np.abs(a.mean(axis=0) - b.mean(axis=0))
    if dx > 7.0 * palm or dy > 4.0 * palm:
        return False
    # A person has one left and one right hand. Only trust the model when it is very sure,
    # because handedness on fists is noisy.
    if side_a and side_b and side_a[0] == side_b[0] and min(side_a[1], side_b[1]) > 0.9:
        return False
    return True


def _centre(*hands):
    c = np.mean([h.mean(axis=0) for h in hands], axis=0)
    return float(c[0]), float(c[1])


def recognize(hands, w, h, sides=None, people=2):
    """hands: list of (21, 2) pixel landmark arrays (display / mirrored coordinates).

    sides: optional list of (handedness label, score). people=1 treats any two hands as a
    pair; with more people, two hands are only combined if they plausibly share an owner.
    """
    n = len(hands)
    poses = [classify_hand(p)[0] for p in hands]
    rec = Recognition(poses=poses)
    side = sides if sides and len(sides) == n else [None] * n

    def together(i, j):
        return people == 1 or same_person(hands[i], hands[j], side[i], side[j])

    # Two-hand gestures first, closest pairs first, each hand used once.
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = hands[i], hands[j]
            if is_heart(a, b):
                candidates.append((0, _d(a.mean(axis=0), b.mean(axis=0)), "hearts", i, j))
            elif poses[i] is not None and poses[i] == poses[j] and poses[i] in DOUBLE and together(i, j):
                candidates.append((1, _d(a.mean(axis=0), b.mean(axis=0)), DOUBLE[poses[i]], i, j))
    used = set()
    for _, _, key, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = hands[i], hands[j]
        g = Gesture(key, _centre(a, b))
        if key == "hearts":
            c = (a[8] + b[8] + a[4] + b[4]) * 0.25
            g.anchor = (float(c[0]), float(c[1]))
        rec.gestures.append(g)

    # One-hand gestures. A person showing two different poses is ambiguous: ignore both.
    free = [i for i in range(n) if i not in used and poses[i] is not None]
    for i in free:
        if poses[i] not in SINGLE or any(j != i and together(i, j) for j in free):
            continue
        p, pose = hands[i], poses[i]
        g = Gesture(SINGLE[pose], _centre(p), single=True)
        if pose.startswith("thumb"):
            g.anchor = thumb_anchor(p, pose, w, h)
        rec.gestures.append(g)
    return rec


def thumb_anchor(p, pose, w, h):
    """Bubble position: beside the fist, on the side facing the middle of the screen."""
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    palm = palm_size(p)
    cx = (x0 + x1) / 2
    side = 1.0 if cx < w / 2 else -1.0
    x = cx + side * ((x1 - x0) / 2 + 1.1 * palm)
    y = (p[4, 1] + 0.2 * palm) if pose == "thumb_up" else (y0 + y1) / 2
    m = 0.12 * h
    return float(np.clip(x, m, w - m)), float(np.clip(y, m, h - m))


# --------------------------------------------------------------------------- tracker

class HandTracker:
    """Runs HandLandmarker on the newest submitted frame in a background thread."""

    STALE = 0.5   # seconds after which old results are dropped

    def __init__(self, w, h, proc_width=640, num_hands=4):
        self.w, self.h = w, h
        self.size = (proc_width, max(2, int(round(h * proc_width / w))))
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.lock = threading.Lock()
        self.new = threading.Event()
        self.frame = None
        self.hands, self.sides = [], []
        self.stamp = 0.0
        self.ms = 0.0
        self.last_ts = -1
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame_bgr):
        with self.lock:
            self.frame = frame_bgr
        self.new.set()

    def latest(self):
        """(hands, handedness) from the newest result, or empty lists if it is stale."""
        with self.lock:
            if time.perf_counter() - self.stamp > self.STALE:
                return [], []
            return self.hands, self.sides

    def _loop(self):
        while self.running:
            if not self.new.wait(0.1):
                continue
            self.new.clear()
            with self.lock:
                frame = self.frame
            if frame is None:
                continue
            t0 = time.perf_counter()
            small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ts = int(t0 * 1000)
            if ts <= self.last_ts:
                ts = self.last_ts + 1
            self.last_ts = ts
            res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            hands = [np.array([[l.x * self.w, l.y * self.h] for l in lms], np.float32)
                     for lms in res.hand_landmarks]
            sides = [(c[0].category_name, c[0].score) for c in res.handedness]
            with self.lock:
                self.hands, self.sides = hands, sides
                self.stamp = time.perf_counter()
                self.ms = (self.stamp - t0) * 1000

    def close(self):
        self.running = False
        self.new.set()
        self.thread.join(timeout=1.0)
        self.lm.close()


# --------------------------------------------------------------------------- debug drawing

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
               (17, 18), (18, 19), (19, 20)]


def draw_hands(img, hands, poses):
    for p, pose in zip(hands, poses):
        col = (80, 255, 120) if pose else (255, 220, 120)
        for a, b in CONNECTIONS:
            cv2.line(img, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), col, 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(img, (int(q[0]), int(q[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
        x, y = int(p[:, 0].min()), int(p[:, 1].min()) - 10
        cv2.putText(img, POSE_LABEL.get(pose, pose), (x, max(20, y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, POSE_LABEL.get(pose, pose), (x, max(20, y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, col, 2, cv2.LINE_AA)
