"""Frame compositing: grade -> background effects -> person (soft mask + rim light) -> foreground effects.

All full-resolution images are preallocated once and reused (allocation is the main cost
at 720p, not the arithmetic).
"""
import cv2
import numpy as np


class Compositor:
    def __init__(self, w, h):
        self.w, self.h = w, h
        f = lambda: np.empty((h, w, 3), np.float32)
        self.img, self.bg, self.m3, self.diff, self.rim3 = f(), f(), f(), f(), f()
        self.mask = np.empty((h, w), np.float32)
        self.edge = np.empty((h, w), np.float32)
        self.out = np.empty((h, w, 3), np.uint8)

    def _rim_map(self, mask_small):
        """Thin band just inside the silhouette, lit by effects behind the person."""
        blur = cv2.GaussianBlur(mask_small, (0, 0), 4.0)
        edge = np.clip(mask_small * (1.0 - blur) * 3.0, 0.0, 1.0)
        edge = cv2.GaussianBlur(edge, (0, 0), 1.0)
        cv2.resize(edge, (self.w, self.h), dst=self.edge, interpolation=cv2.INTER_LINEAR)
        return self.edge

    def compose(self, frame, active, mask_small=None):
        """frame: uint8 BGR. active: alive effects. mask_small: low-res float32 person alpha or None."""
        if not active:
            return frame
        img = self.img
        cv2.multiply(frame, (1.0, 1.0, 1.0, 0.0), dst=img, scale=1.0 / 255.0, dtype=cv2.CV_32F)
        for e in active:
            e.grade(img)

        if mask_small is None:
            canvas = img
            for e in active:
                e.draw_back(canvas)
        else:
            bg = self.bg
            np.copyto(bg, img)
            for e in active:
                e.draw_back(bg)
            person = img
            rims = [r for r in (e.rim() for e in active) if r is not None]
            if rims:
                col = sum(c * s for c, s in rims)
                edge = self._rim_map(mask_small)
                cv2.merge([edge, edge, edge], self.rim3)
                cv2.multiply(self.rim3, tuple(float(c) for c in col) + (0.0,), dst=self.rim3)
                cv2.add(person, self.rim3, dst=person)
            cv2.resize(mask_small, (self.w, self.h), dst=self.mask, interpolation=cv2.INTER_LINEAR)
            cv2.merge([self.mask, self.mask, self.mask], self.m3)
            cv2.subtract(person, bg, dst=self.diff)
            cv2.multiply(self.diff, self.m3, dst=self.diff)
            cv2.add(bg, self.diff, dst=bg)
            canvas = bg

        for e in active:
            e.draw_front(canvas)
        return cv2.convertScaleAbs(canvas, dst=self.out, alpha=255.0)
