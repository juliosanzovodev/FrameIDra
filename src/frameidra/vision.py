"""Local template tracking and recognition on tightly cropped lines."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .layout import normalizar, renderizar


def gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty uint8 image")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    raise ValueError("Expected grayscale or BGR")


@dataclass(frozen=True)
class Match:
    box: tuple[int, int, int, int]
    score: float


class Tracker:
    """Track a reference patch near its last position without updating its appearance."""
    def __init__(self, frame, box, *, threshold=.65, radius=48):
        image = gray(frame)
        x, y, r, b = map(int, box)
        h, w = image.shape
        if not (0 <= x < r <= w and 0 <= y < b <= h and 0 < threshold <= 1
                and isinstance(radius, int) and radius > 0):
            raise ValueError("Invalid box, search radius or threshold")
        self.patch = image[y:b, x:r].copy()
        if self.patch.std() < 3:
            raise ValueError("Select a patch with visible contrast")
        self.shape = image.shape
        self.x, self.y = x, y
        self.radius, self.threshold = radius, threshold

    def update(self, frame):
        image = gray(frame)
        if image.shape != self.shape:
            raise ValueError("Frame dimensions changed")
        h, w = self.patch.shape
        x, y = max(0, self.x-self.radius), max(0, self.y-self.radius)
        area = image[y:self.y+h+self.radius, x:self.x+w+self.radius]
        surface = cv.matchTemplate(area, self.patch, cv.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv.minMaxLoc(surface)
        if score < self.threshold:
            return None
        self.x, self.y = x+dx, y+dy
        return Match((self.x, self.y, self.x+w, self.y+h), score)


class LineReader:
    """Rank single-line crops against a finite, caller-supplied vocabulary."""
    def __init__(self, labels, *, threshold=.65, margin=.08):
        self.labels = tuple(labels)
        if (len(self.labels) < 2 or any(not isinstance(s, str) or not s.strip()
                or '\n' in s for s in self.labels) or len(set(self.labels)) != len(self.labels)
                or not 0 < threshold <= 1 or not 0 <= margin <= 1):
            raise ValueError("Use distinct nonempty labels and valid score limits")
        self.threshold, self.margin = threshold, margin
        self.templates = [self._features(renderizar(s)) for s in self.labels]
        if any(t is None for t in self.templates):
            raise ValueError("Unsupported label")

    @staticmethod
    def _features(image):
        if np.ptp(image) < 25:
            return None
        _, mask = cv.threshold(image, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        if np.mean(mask) > 127:
            mask = 255-mask
        return normalizar(mask)

    def read(self, crop):
        line = self._features(gray(crop))
        if line is None:
            return None
        scores = [cv.matchTemplate(line, t, cv.TM_CCOEFF_NORMED).item()
                  for t in self.templates]
        second, first = np.argsort(scores)[-2:]
        if scores[first] < self.threshold or scores[first]-scores[second] < self.margin:
            return None
        return self.labels[first]
