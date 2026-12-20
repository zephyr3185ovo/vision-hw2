"""Four-armor turret geometry and projection model.

The target is a rotating four-plate assembly.  Adjacent plates alternate
between a lower and an upper mounting height (measured from the source
videos), so each plate has a fixed vertical offset of +/- height_offset.
Camera coordinates follow OpenCV: +X right, +Y down, +Z forward.
"""
from dataclasses import dataclass
from math import cos, sin, pi
from typing import List, Dict

import numpy as np


@dataclass
class TurretGeometry:
    f: float = 1000.0
    cx: float = 720.0
    cy: float = 540.0
    cx_world: float = 0.0734
    cy_world: float = -0.1586
    cz: float = 1.7408
    radius: float = 0.21065
    height_offset: float = 0.03024
    plate_w: float = 0.185
    plate_h: float = 0.084
    bar_h: float = 0.060
    led_gap: float = 0.135

    def copy(self) -> "TurretGeometry":
        return TurretGeometry(**vars(self))


def _project_point(P, g: TurretGeometry):
    z = max(1e-6, P[2])
    return g.cx + g.f * P[0] / z, g.cy + g.f * P[1] / z


def plate_centers(yaw: float, g: TurretGeometry):
    """Plate centre and outward normal for the four plates at a given yaw."""
    out = []
    for k in range(4):
        a = yaw + k * pi / 2.0
        # Even plates are mounted lower (+Y is down in the image), odd upper.
        y_off = g.height_offset if k % 2 == 0 else -g.height_offset
        C = np.array([g.cx_world + g.radius * sin(a),
                      g.cy_world + y_off,
                      g.cz + g.radius * cos(a)], dtype=float)
        n = np.array([sin(a), 0.0, cos(a)], dtype=float)
        out.append((k, a, C, n))
    return out


def project_plates(g: TurretGeometry, yaw: float, with_box: bool = True) -> List[Dict]:
    """Project all four plates.  `visible` means the outward face looks at
    the camera (not merely in front of the image plane).  Box is the
    axis-aligned bounding box of the projected plate rectangle."""
    out = []
    for k, a, C, n in plate_centers(yaw, g):
        u, v = _project_point(C, g)
        h = g.f * g.bar_h / max(1e-6, C[2])
        # A plate is treated as a full, detectable armor when its face is
        # within 60 degrees of pointing at the camera.  Near-edge-on plates
        # can contribute a single LED to an adjacent detection but do not
        # form a complete armor.
        visible = bool(np.dot(n, C) < 0.0 and cos(a) < -0.38)
        item = dict(idx=k, angle=a, center=C, normal=n, u=u, v=v, h=h,
                    visible=visible)
        if with_box:
            t = np.array([cos(a), 0.0, -sin(a)])
            up = np.array([0.0, 1.0, 0.0])
            pts = []
            for sw in (-0.5, 0.5):
                for sh in (-0.5, 0.5):
                    P = C + sw * g.plate_w * t + sh * g.plate_h * up
                    pts.append(_project_point(P, g))
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            item["box"] = (min(xs), min(ys), max(xs), max(ys))
            item["corners"] = pts
        out.append(item)
    return out
