"""iPhone-style Reactions for a webcam: person segmentation + layered visual effects.

Keys: 1-8 trigger effects, d debug, s segmentation on/off, r record, q / ESC quit.
"""
import argparse
import os
import threading
import time

import cv2
import numpy as np

from compositor import Compositor
from effects import EFFECT_KEYS, EffectManager
from gestures import HandTracker, draw_hands, recognize
from trigger import GestureTrigger

WINDOW = "Reactions"


def list_cameras():
    """Camera names in DirectShow order (= OpenCV CAP_DSHOW index). Empty if unknown."""
    if os.name != "nt":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []


def pick_camera(arg, names):
    """`arg` is an index, a name fragment (e.g. "iriun"), or "auto" (first non-virtual camera)."""
    if arg.isdigit():
        return int(arg)
    if arg == "auto":
        for i, n in enumerate(names):
            if "obs" not in n.lower():
                return i
        return 0
    for i, n in enumerate(names):
        if arg.lower() in n.lower():
            return i
    raise SystemExit(f"No camera matching '{arg}'. Available: {names or 'unknown (pip install pygrabber)'}")


class Camera:
    """Grabs frames on a background thread so the render loop never waits on the driver."""

    def __init__(self, index, width, height, fps=30, mjpg=False):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera {index}")
        if mjpg:
            # Faster for USB webcams, but virtual cameras (Iriun, OBS) don't support it.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Phone/virtual cameras send a few corrupt frames right after a format change.
        frame, t0 = None, time.perf_counter()
        while time.perf_counter() - t0 < 0.8:
            ok, f = self.cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            raise SystemExit(f"Camera {index} gives no frames")
        self.frame = frame
        self.seq = 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
                    self.seq += 1
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return self.frame, self.seq

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


class Recorder:
    """Writes the clean output (no HUD) at a fixed fps, repeating/dropping frames to stay real-time."""

    def __init__(self, size, fps=30.0):
        os.makedirs("recordings", exist_ok=True)
        self.path = os.path.join("recordings", time.strftime("reactions_%Y%m%d_%H%M%S.mp4"))
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.fps = fps
        self.t0 = time.perf_counter()
        self.count = 0

    def write(self, frame):
        due = int((time.perf_counter() - self.t0) * self.fps) + 1
        while self.count < due:
            self.writer.write(frame)
            self.count += 1

    def close(self):
        self.writer.release()
        return self.path


def pill(img, text, org, scale=0.55, color=(255, 255, 255), bg=(0, 0, 0), alpha=0.45):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0, x1, y1 = x - 8, y - th - 7, x + tw + 8, y + base + 5
    roi = img[max(0, y0):y1, max(0, x0):x1]
    roi[:] = (roi * (1 - alpha) + np.array(bg) * alpha).astype(np.uint8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return y1


def draw_hud(img, fps, seg_on, seg_available, debug, recording, active, mask_small):
    h, w = img.shape[:2]
    y = 28
    if seg_available and not seg_on:
        # Without segmentation, "behind the body" effects cover the person: make that obvious.
        y = pill(img, "Segmentasi OFF - efek tidak di belakang badan (tekan S)", (14, y),
                 color=(120, 200, 255)) + 22
    if debug:
        y = pill(img, f"FPS {fps:4.1f}   seg {'ON' if seg_on else 'OFF'}", (14, y)) + 22
        names = ", ".join(e.name for e in active) or "-"
        y = pill(img, f"active: {names}", (14, y)) + 22
        keys = "  ".join(f"{i + 1}:{cls.name}" for i, (_, cls) in enumerate(EFFECT_KEYS))
        pill(img, keys, (14, h - 16), scale=0.45)
        if mask_small is not None:
            thumb = cv2.resize((mask_small * 255).astype(np.uint8), (w // 6, h // 6))
            th, tw = thumb.shape
            img[h - th - 40:h - 40, w - tw - 14:w - 14] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    if recording and int(time.time() * 2) % 2 == 0:
        cv2.circle(img, (w - 30, 30), 9, (40, 40, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "REC", (w - 78, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 255), 2, cv2.LINE_AA)


class Perception:
    """Mirrors and segments each new camera frame on a worker thread.

    The frame and its mask are published together, so they never get out of step, and the
    render loop no longer spends 6-9 ms per frame waiting for the segmentation model.
    """

    def __init__(self, cam, segmenter, tracker, mirror, seg_on):
        self.cam, self.segmenter, self.tracker, self.mirror = cam, segmenter, tracker, mirror
        self.seg_on = seg_on
        self.frames = 0                 # camera frames processed
        self.seg_ms = 0.0
        self.error = None
        first = cam.read()[0]
        self.result = (cv2.flip(first, 1) if mirror else first, None)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def latest(self):
        """(frame, mask or None)."""
        if self.error:
            raise self.error
        frame, mask = self.result
        return frame, mask if self.seg_on else None

    def _loop(self):
        last_seq, was_on = -1, False
        try:
            while self.running:
                frame, seq = self.cam.read()
                if seq == last_seq:
                    time.sleep(0.002)
                    continue
                last_seq = seq
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                mask, on = None, self.seg_on
                if on:
                    if not was_on:
                        self.segmenter.reset()
                    t0 = time.perf_counter()
                    mask = self.segmenter.process(frame)
                    self.seg_ms = (time.perf_counter() - t0) * 1000
                was_on = on
                self.result = (frame, mask)
                self.frames += 1
                if self.tracker:
                    self.tracker.submit(frame)
        except Exception as exc:        # surface it in the main loop instead of freezing
            self.error = exc

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)


def draw_progress(img, name, frac, cx):
    """Small 'hold to trigger' bar at the bottom, under the person making the gesture."""
    h, w = img.shape[:2]
    bw, bh = int(w * 0.2), 8
    x0, y0 = int(min(max(cx - bw / 2, 14), w - bw - 14)), h - 46
    (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    pill(img, name, (x0 + (bw - tw) // 2, y0 - 12), scale=0.6)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (60, 60, 60), -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0), (x0 + int(bw * frac), y0 + bh), (90, 230, 255), -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", default="auto",
                    help="index, part of the name (e.g. iriun), or auto = first non-OBS camera")
    ap.add_argument("--mjpg", action="store_true", help="request MJPG (USB webcams only)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-mirror", action="store_true", help="don't flip the image horizontally")
    ap.add_argument("--no-seg", action="store_true", help="start with segmentation off")
    ap.add_argument("--no-gestures", action="store_true", help="keyboard only, no hand tracking")
    ap.add_argument("--people", type=int, choices=(1, 2), default=2,
                    help="how many people can make gestures (1 = lighter hand tracking)")
    ap.add_argument("--fps", type=float, default=30.0, help="render rate (effects stay smooth at this rate)")
    args = ap.parse_args()
    # Our images are small enough that 16 OpenCV threads mostly fight each other and MediaPipe.
    cv2.setNumThreads(4)

    names = list_cameras()
    for i, n in enumerate(names):
        print(f"[camera] {i}: {n}")
    index = pick_camera(args.camera, names)
    cam = Camera(index, args.width, args.height, mjpg=args.mjpg)
    frame, _ = cam.read()
    h, w = frame.shape[:2]
    label = names[index] if index < len(names) else f"#{index}"
    print(f"[camera] using {index}: {label} at {w}x{h}")

    segmenter = None
    try:
        from segmentation import PersonSegmenter
        segmenter = PersonSegmenter(w, h)
    except Exception as exc:          # app still works, effects just draw over everything
        print(f"[segmentation] disabled: {exc}")
    seg_on = segmenter is not None and not args.no_seg

    tracker = None
    if not args.no_gestures:
        try:
            tracker = HandTracker(w, h, num_hands=2 * args.people)
        except Exception as exc:      # keyboard shortcuts still work
            print(f"[gestures] disabled: {exc}")
    # With two people side by side a gesture may travel less before it counts as someone else's.
    trig = GestureTrigger(reach=w * (0.2 if args.people > 1 else 1.5))
    hands, rec = [], None

    fx = EffectManager(w, h, people=args.people)
    comp = Compositor(w, h)
    debug = False
    recorder = None
    fps = 0.0
    target_dt = 1.0 / args.fps
    last = time.perf_counter()
    percept = Perception(cam, segmenter, tracker, not args.no_mirror, seg_on)
    perf = dict(n=0, cam=0, fx=0.0, t0=time.perf_counter())

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, w, h)

    try:
        while True:
            tick = time.perf_counter()
            # The render loop runs at a steady rate. Phone/Wi-Fi cameras (Iriun) often drop to
            # 8-15 fps; when no new frame arrived we redraw the last one, so effects stay smooth.
            base, mask_small = percept.latest()

            if tracker:
                hands, sides = tracker.latest()
                rec = recognize(hands, w, h, sides, people=args.people)
                fired, seen = trig.update(rec.gestures, min(tick - last, 0.1), tick)
                for track in fired:
                    track.effect = fx.trigger(track.key, track.gesture.anchor)
                    print(f"[gesture] {track.effect.name}", flush=True)
                for track in seen:          # hearts / thumbs stick to the hand while it is held
                    if track.effect and track.effect.alive and track.gesture.anchor:
                        track.effect.follow(track.gesture.anchor)

            dt = min(tick - last, 0.1)
            last = tick
            fps = fps * 0.9 + (1.0 / max(dt, 1e-3)) * 0.1
            t1 = time.perf_counter()
            fx.update(dt)
            active = fx.active()
            out = comp.compose(base, active, mask_small)
            t2 = time.perf_counter()

            # Performance line every 5 s, so slow spots show up in the terminal.
            perf["n"] += 1
            perf["fx"] += t2 - t1
            span = t2 - perf["t0"]
            if span >= 5.0:
                n = perf["n"]
                names = ", ".join(e.name for e in active) or "-"
                cam_fps = (percept.frames - perf["cam"]) / span
                hand_ms = f"{tracker.ms:4.1f} ms" if tracker else "OFF"
                print(f"[perf] render {n / span:5.1f} fps | camera {cam_fps:5.1f} fps | hands {hand_ms} | "
                      f"seg {'OFF' if not seg_on else f'{percept.seg_ms:4.1f} ms'} | "
                      f"effects {perf['fx'] / n * 1000:5.1f} ms | active: {names}", flush=True)
                if cam_fps < 3:
                    print("[camera] almost no frames arriving: is another app (or another copy of "
                          "this one) using the camera?", flush=True)
                perf.update(n=0, cam=percept.frames, fx=0.0, t0=t2)

            if recorder:
                recorder.write(out)
            view = out.copy()
            draw_hud(view, fps, seg_on, segmenter is not None, debug, recorder is not None, active,
                     mask_small if debug else None)
            if tracker:
                for key, frac, pos in trig.progress(tick):
                    draw_progress(view, fx.effects[key].name, frac, pos[0] if args.people > 1 else w / 2)
                if debug and rec:
                    draw_hands(view, hands, rec.poses)
            cv2.imshow(WINDOW, view)

            wait = int((target_dt - (time.perf_counter() - tick)) * 1000)
            key = cv2.waitKey(max(1, wait)) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("8"):
                fx.trigger_index(key - ord("1"))
                print(f"[key] {EFFECT_KEYS[key - ord('1')][1].name}", flush=True)
            elif key == ord("d"):
                debug = not debug
            elif key == ord("s") and segmenter is not None:
                seg_on = percept.seg_on = not seg_on
                print(f"[key] segmentation {'ON' if seg_on else 'OFF'}", flush=True)
            elif key == ord("r"):
                if recorder:
                    print(f"[record] saved {recorder.close()}")
                    recorder = None
                else:
                    recorder = Recorder((w, h))
                    print(f"[record] recording to {recorder.path}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder:
            print(f"[record] saved {recorder.close()}")
        percept.close()
        cam.release()
        if tracker:
            tracker.close()
        if segmenter:
            segmenter.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
