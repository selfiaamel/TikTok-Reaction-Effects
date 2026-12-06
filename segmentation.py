"""Real-time person segmentation (MediaPipe Tasks ImageSegmenter) with temporal smoothing.

The mask is processed at quarter resolution: contrast-tightened, blended with the previous
frame (faster where it changes, so motion doesn't lag but static edges don't flicker),
feathered, then upscaled. Upscaling a blurred low-res mask gives a natural soft edge.
"""
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from models import ensure_model


class PersonSegmenter:
    def __init__(self, w, h):
        self.w, self.h = w, h
        landscape = w / h > 1.4
        name = "selfie_segmenter_landscape.tflite" if landscape else "selfie_segmenter.tflite"
        self.in_size = (256, 144) if landscape else (256, 256)
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(name)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.seg = vision.ImageSegmenter.create_from_options(opts)
        self.small_size = (max(64, w // 4), max(36, h // 4))
        self.prev = None
        self.last_ts = -1

    def process(self, frame_bgr):
        """Return the smoothed low-res person mask (float32 0..1, quarter resolution)."""
        small = cv2.resize(frame_bgr, self.in_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts = int(time.perf_counter() * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        res = self.seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        masks = res.confidence_masks
        # Selfie model: index 1 = person when two masks are returned, else the single mask is person.
        m = masks[1] if len(masks) > 1 else masks[0]
        m = np.asarray(m.numpy_view(), np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        m = cv2.resize(m, self.small_size, interpolation=cv2.INTER_LINEAR)
        m = np.clip((m - 0.3) / 0.4, 0.0, 1.0)
        m = m * m * (3.0 - 2.0 * m)

        if self.prev is None or self.prev.shape != m.shape:
            self.prev = m
        else:
            rate = np.clip(0.35 + np.abs(m - self.prev) * 1.8, 0.0, 1.0)
            self.prev = self.prev + (m - self.prev) * rate
        return cv2.GaussianBlur(self.prev, (0, 0), 0.9)

    def reset(self):
        self.prev = None

    def close(self):
        self.seg.close()
