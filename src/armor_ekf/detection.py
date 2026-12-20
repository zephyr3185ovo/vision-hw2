"""Armor-plate detection for the RoboMaster-style LED armor plates.

The detector works on the raw, very dark camera frames:

1. threshold the saturated blue LED bars,
2. clean the binary mask and split it into vertical bar candidates,
3. pair bars that belong to the same armor plate,
4. return an axis-aligned box and the projected plate centre for every pair.

Only complete (two-bar) armor plates are reported as detections.  Single LED
bars that appear at the edge of a square four-plate turret are intentionally
discarded; they carry too little geometric information and are never needed by
the tracker.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class LightBar:
    x: int
    y: int
    w: int
    h: int
    cx: float
    cy: float
    area: int

    @property
    def x1(self) -> float:
        return float(self.x)

    @property
    def y1(self) -> float:
        return float(self.y)

    @property
    def x2(self) -> float:
        return float(self.x + self.w)

    @property
    def y2(self) -> float:
        return float(self.y + self.h)


@dataclass
class ArmorDetection:
    """One detected armor plate in image coordinates."""

    # outer axis-aligned box (what the visualiser draws in green)
    x1: float
    y1: float
    x2: float
    y2: float
    # centre of the box (used as the plate-centre measurement)
    cx: float
    cy: float
    # centre-to-centre distance between the two LED bars
    bar_gap: float
    bar_height: float
    left: LightBar
    right: LightBar
    score: float = 0.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


# ---------------------------------------------------------------------------
# LED-bar extraction
# ---------------------------------------------------------------------------

def _merge_bar_fragments(bars: List[LightBar]) -> List[LightBar]:
    """Merge very close fragments (glare splits one LED bar into two blobs)."""
    if len(bars) < 2:
        return bars
    merged = True
    bars = sorted(bars, key=lambda b: b.area, reverse=True)
    while merged:
        merged = False
        out: List[LightBar] = []
        used = [False] * len(bars)
        for i, a in enumerate(bars):
            if used[i]:
                continue
            x1, y1, x2, y2 = a.x1, a.y1, a.x2, a.y2
            area = a.area
            ax, ay = a.cx, a.cy
            ah = a.h
            for j in range(i + 1, len(bars)):
                if used[j]:
                    continue
                b = bars[j]
                # Same column and overlapping / adjacent vertically.
                col_close = abs(a.cx - b.cx) < max(10.0, 0.45 * max(a.w, b.w))
                row_close = not (b.y1 > a.y2 + 0.35 * max(ah, b.h) or
                                 b.y2 < a.y1 - 0.35 * max(ah, b.h))
                if col_close and row_close:
                    x1, y1 = min(x1, b.x1), min(y1, b.y1)
                    x2, y2 = max(x2, b.x2), max(y2, b.y2)
                    area += b.area
                    used[j] = True
                    merged = True
            cy = (y1 + y2) * 0.5
            out.append(LightBar(int(round(x1)), int(round(y1)),
                                int(round(x2 - x1)), int(round(y2 - y1)),
                                (x1 + x2) * 0.5, cy, int(area)))
        bars = sorted(out, key=lambda b: b.area, reverse=True)
        # remove nested duplicates (one tall bar containing a fragment)
        clean: List[LightBar] = []
        for b in bars:
            duplicate = False
            for c in clean:
                if (abs(b.cx - c.cx) < 0.5 * min(b.w, c.w) + 3 and
                        abs(b.cy - c.cy) < 0.5 * min(b.h, c.h) + 3):
                    duplicate = True
                    break
            if not duplicate:
                clean.append(b)
        bars = sorted(clean, key=lambda b: b.cx)
    return bars


def detect_light_bars(frame_bgr: np.ndarray,
                      roi: Optional[Tuple[int, int, int, int]] = None) -> List[LightBar]:
    """Return vertical saturated-blue LED bar candidates.

    roi is (x0, y0, x1, y1) in pixels and can be used to ignore known
    clutter.  The caller may pass None for a full-frame search.
    """
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        area = frame_bgr[y0:y1, x0:x1]
    else:
        x0 = y0 = 0
        area = frame_bgr

    # LED bars are the only strongly saturated blue objects in these frames.
    b, g, r = cv2.split(area)
    bb = b.astype(np.int16)
    gg = g.astype(np.int16)
    rr = r.astype(np.int16)
    mask = ((bb > 135) & ((bb - rr) > 55) & ((bb - gg) > 15) &
            (rr < 155) & (gg < 235)).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

    bars: List[LightBar] = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < 45 or a > 1600:
            continue
        if h < 22 or h > 56:
            continue
        if w < 4 or w > 30:
            continue
        aspect = h / max(w, 1)
        if aspect < 1.35 or aspect > 8.0:
            continue
        # A LED bar is a compact, solid blob.
        if a / float(w * h) < 0.32:
            continue
        if h / max(1.0, float(area.shape[0])) < 0.012:
            continue
        bars.append(LightBar(x + x0, y + y0, w, h,
                             centroids[i][0] + x0, centroids[i][1] + y0, a))

    # Do not merge vertically separated blobs here: at corner-on views the
    # edge-on side plate contributes an extra short LED directly above/below
    # one of the two main plates, so an aggressive merge would destroy the
    # true bars.  The 3x3 closing already joins glare fragments inside a bar.
    return sorted(bars, key=lambda b: b.cx)


# ---------------------------------------------------------------------------
# Bar pairing
# ---------------------------------------------------------------------------

@dataclass
class _Pair:
    i: int
    j: int
    score: float
    gap: float
    avg_h: float


def _pair_score(a: LightBar, b: LightBar) -> Optional[_Pair]:
    if a.cx > b.cx:
        a, b = b, a
    avg_h = 0.5 * (a.h + b.h)
    gap = b.cx - a.cx
    if gap <= 10:
        return None
    ratio = gap / max(avg_h, 1.0)
    # Frontal / oblique plates project their LED pair to roughly 0.8-2.7 bar
    # heights.  Adjacent plates at a corner are separated by about 3+ heights,
    # which is what keeps the two true pairs from cross-pairing.
    if ratio < 0.78 or ratio > 2.75:
        return None
    dy = abs(a.cy - b.cy) / max(avg_h, 1.0)
    dh = abs(a.h - b.h) / max(avg_h, 1.0)
    if dy > 0.30 or dh > 0.28:
        return None
    slope = abs(b.cy - a.cy) / gap
    if slope > 0.38:
        return None
    # Tilt of each bar is implicitly constrained by the connected-component
    # shape filter (tall and narrow).  Prefer equal heights, equal y and a
    # frontal-ish projected width.
    score = 2.0 - 0.55 * abs(ratio - 1.75) - 1.6 * dy - 0.9 * dh - 0.6 * slope
    return _Pair(0, 0, score, gap, avg_h)


def _best_matching(bars: Sequence[LightBar], max_plates: int = 2
                   ) -> List[Tuple[int, int, float]]:
    """Choose non-overlapping bar pairs maximising total pair score."""
    n = len(bars)
    candidates: List[_Pair] = []
    for i, j in combinations(range(n), 2):
        p = _pair_score(bars[i], bars[j])
        if p is not None:
            p.i, p.j = i, j
            candidates.append(p)

    best: Tuple[float, List[Tuple[int, int, float]]] = (0.0, [])

    def rec(start: int, used: set, chosen: List[Tuple[int, int, float]],
            total: float) -> None:
        nonlocal best
        # Compare with best; each pair also gets a small bonus so two valid
        # pairs beat one valid pair when both are geometrically plausible.
        rank = total + 0.35 * len(chosen)
        if rank > best[0]:
            best = (rank, list(chosen))
        if len(chosen) >= max_plates:
            return
        for k in range(start, len(candidates)):
            p = candidates[k]
            if p.i in used or p.j in used:
                continue
            used.add(p.i)
            used.add(p.j)
            chosen.append((p.i, p.j, p.score))
            rec(k + 1, used, chosen, total + p.score)
            chosen.pop()
            used.remove(p.i)
            used.remove(p.j)

    rec(0, set(), [], 0.0)
    return best[1]


def detect_armors(frame_bgr: np.ndarray,
                  roi: Optional[Tuple[int, int, int, int]] = None,
                  max_plates: int = 2) -> List[ArmorDetection]:
    """Detect complete armor plates (two LED bars + body) in one frame."""
    bars = detect_light_bars(frame_bgr, roi=roi)
    if len(bars) < 2:
        return []

    pairs = _best_matching(bars, max_plates=max_plates)
    detections: List[ArmorDetection] = []
    for i, j, score in pairs:
        a, b = bars[i], bars[j]
        if a.cx > b.cx:
            a, b = b, a
        avg_h = 0.5 * (a.h + b.h)
        # The plate body is a bit wider than the LED pair and extends slightly
        # beyond the bar ends (the white digit is taller than the LEDs).
        pad_x = 0.36 * avg_h
        pad_y = 0.20 * avg_h
        x1 = min(a.x, b.x) - pad_x
        x2 = max(a.x + a.w, b.x + b.w) + pad_x
        y1 = min(a.y, b.y) - pad_y
        y2 = max(a.y + a.h, b.y + b.h) + pad_y
        detections.append(ArmorDetection(
            x1=x1, y1=y1, x2=x2, y2=y2,
            cx=0.5 * (x1 + x2), cy=0.5 * (y1 + y2),
            bar_gap=abs(b.cx - a.cx), bar_height=avg_h,
            left=a, right=b, score=score,
        ))
    detections.sort(key=lambda d: d.cx)
    return detections


def draw_detections(frame_bgr: np.ndarray, detections: Sequence[ArmorDetection],
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2,
                    labels: Optional[Sequence[str]] = None) -> np.ndarray:
    """Draw green recognition boxes on a copy of the frame."""
    out = frame_bgr.copy()
    for k, d in enumerate(detections):
        p1 = (int(round(d.x1)), int(round(d.y1)))
        p2 = (int(round(d.x2)), int(round(d.y2)))
        cv2.rectangle(out, p1, p2, color, thickness, cv2.LINE_AA)
        if labels is not None and k < len(labels):
            text = labels[k]
        else:
            text = "ARMOR"
        scale = 0.60
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        tx = max(0, min(out.shape[1] - tw - 4, int(round(d.x1))))
        ty = max(th + 4, int(round(d.y1)) - 5)
        cv2.rectangle(out, (tx, ty - th - 4), (tx + tw + 4, ty + 2), color, -1)
        cv2.putText(out, text, (tx + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def brighten_for_display(frame_bgr: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    """Lift the very dark source footage for human-readable output videos."""
    lut = np.array([min(255, int(round((i / 255.0) ** gamma * 255)))
                    for i in range(256)], dtype=np.uint8)
    return cv2.LUT(frame_bgr, lut)
