"""Eight-state EKF for the four-armor rotating target.

State (camera frame, metres / radians):
    [X, Y, Z, vX, vY, vZ, yaw, omega]

The whole-vehicle model is the four-plate turret from model.py.  Plates 0/2
are the lower pair and plates 1/3 the upper pair.  Measurements are the
image centre (u, v) and LED-bar height (h) of one or two visible armors.
"""
from dataclasses import dataclass
from math import pi, sin, cos, acos
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment, brentq

from .model import TurretGeometry, project_plates


@dataclass
class EKFConfig:
    dt: float = 1.0 / 150.0
    sigma_u: float = 3.5
    sigma_v: float = 2.5
    sigma_h: float = 0.9
    sigma_gap: float = 6.0
    q_trans: float = 0.25       # continuous white-acceleration density
    q_alpha: float = 0.1        # continuous angular-acceleration density
    gate_chi2: float = 60.0
    assoc_sigma_u: float = 7.0
    assoc_sigma_v: float = 5.0
    assoc_sigma_h: float = 1.8
    assoc_sigma_gap: float = 12.0


class ArmorEKF:
    def __init__(self, geom: TurretGeometry, cfg: Optional[EKFConfig] = None):
        self.g = geom.copy()
        self.cfg = cfg or EKFConfig()
        self.x = np.zeros(8)
        self.P = np.eye(8)
        self.initialized = False
        self.last_nis = 0.0
        self.updates = 0
        self.misses = 0

    # ------------------------------------------------------------------ state
    def _plate_center(self, x, k):
        X, Y, Z, yaw = x[0], x[1], x[2], x[6]
        a = yaw + k * pi / 2.0
        yoff = self.g.height_offset if k % 2 == 0 else -self.g.height_offset
        C = np.array([X + self.g.radius * sin(a),
                      Y + yoff,
                      Z + self.g.radius * cos(a)])
        return a, C

    def measurement(self, x, k):
        a, C = self._plate_center(x, k)
        z = max(1e-6, C[2])
        u = self.g.cx + self.g.f * C[0] / z
        v = self.g.cy + self.g.f * C[1] / z
        h = self.g.f * self.g.bar_h / z
        # Projected centre-to-centre separation of the two LED bars.  This
        # depends on |cos(a)| and removes the translation / yaw ambiguity of
        # a single armour centre at oblique views.
        t = np.array([cos(a), 0.0, -sin(a)])
        P1 = C + 0.5 * self.g.led_gap * t
        P2 = C - 0.5 * self.g.led_gap * t
        u1 = self.g.cx + self.g.f * P1[0] / max(1e-6, P1[2])
        u2 = self.g.cx + self.g.f * P2[0] / max(1e-6, P2[2])
        gap = abs(u1 - u2)
        return np.array([u, v, h, gap]), cos(a)

    def _jacobian(self, x, k):
        z0, _ = self.measurement(x, k)
        H = np.zeros((4, 8))
        eps = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4, 1e-4])
        for j in range(8):
            xp = x.copy()
            xm = x.copy()
            xp[j] += eps[j]
            xm[j] -= eps[j]
            zp, _ = self.measurement(xp, k)
            zm, _ = self.measurement(xm, k)
            H[:, j] = (zp - zm) / (2 * eps[j])
        return H

    # -------------------------------------------------------------------- init
    def _gap_for_plate_centre(self, Cx, Cz, a):
        t = np.array([cos(a), 0.0, -sin(a)])
        P1 = np.array([Cx, 0.0, Cz]) + 0.5 * self.g.led_gap * t
        P2 = np.array([Cx, 0.0, Cz]) - 0.5 * self.g.led_gap * t
        u1 = self.g.cx + self.g.f * P1[0] / max(1e-6, P1[2])
        u2 = self.g.cx + self.g.f * P2[0] / max(1e-6, P2[2])
        return abs(u1 - u2)

    def init_candidates(self, det, omega: float = -7.4):
        """Return both gap-consistent initial states from one armor.

        One detection gives the plate centre in 3-D, but the LED-gap and bar
        height relation has two roots for the plate angle: one on each side
        of face-on.  They correspond to the target approaching or receding
        from the camera and cannot be told apart from a single frame.  The
        caller runs both hypotheses briefly and keeps the one whose EKF
        innovations stay consistent.  Low armors are even plates, upper ones
        odd plates; we use k=0 / k=1 as the canonical label.
        """
        g = self.g
        v_mid = g.cy + g.f * g.cy_world / max(1e-6, g.cz - g.radius)
        low = det["cy"] > v_mid
        k = 0 if low else 1
        cz = g.f * g.bar_h / max(1e-6, det["h"])
        Cx = (det["cx"] - g.cx) * cz / g.f
        Cy = (det["cy"] - g.cy) * cz / g.f
        roots = []
        for lo, hi in ((pi - 1.30, pi - 1e-5), (pi + 1e-5, pi + 1.30)):
            aa = np.linspace(lo, hi, 261)
            dd = np.array([self._gap_for_plate_centre(Cx, cz, a) - det["gap"]
                           for a in aa])
            for i in range(len(aa) - 1):
                if dd[i] == 0.0 or dd[i] * dd[i + 1] < 0.0:
                    roots.append(brentq(
                        lambda a: self._gap_for_plate_centre(Cx, cz, a) - det["gap"],
                        aa[i], aa[i + 1]))
        out = []
        for a in roots:
            yaw = a - k * pi / 2.0
            X = Cx - g.radius * sin(a)
            Y = Cy - (g.height_offset if k % 2 == 0 else -g.height_offset)
            Z = cz - g.radius * cos(a)
            state = np.array([X, Y, Z, 0.0, 0.0, 0.0, yaw, omega], dtype=float)
            out.append(dict(state=state, a=a, k=k, side="future" if a > pi else "past"))
        return out

    def set_state(self, state, pos_sigma=0.03, vel_sigma=0.5, yaw_sigma=0.08, omega_sigma=1.5):
        self.x = np.array(state, dtype=float)
        self.P = np.diag([pos_sigma ** 2] * 3 + [vel_sigma ** 2] * 3 +
                         [yaw_sigma ** 2, omega_sigma ** 2])
        self.initialized = True

    def init_from_detection(self, det, g: TurretGeometry, omega: float = -7.4,
                            yaw_override: Optional[float] = None,
                            offset_sign: int = 1):
        """Initialise the whole-vehicle state from one complete armor.

        `det` is a dict with cx, cy, h, gap.  Low plates are even-indexed and
        upper plates odd-indexed.  The LED-gap / bar-height ratio measures
        |cos(angle to camera)|; offset_sign=+1 means the plate is approaching
        face-on (a > pi for omega < 0), -1 means it has just passed face-on.
        This removes the near-face-on left/right ambiguity before the first
        EKF update.  If yaw_override is supplied it overrides that estimate.
        """
        g = self.g
        # Projected image row of the vehicle centre (not the camera centre):
        # low plates are below this row and high plates above it.
        v_mid = g.cy + g.f * g.cy_world / max(1e-6, g.cz - g.radius)
        low = det["cy"] > v_mid
        k = 0 if low else 1
        if yaw_override is None:
            ratio = det["gap"] / max(1e-6, det["h"])
            cos_mag = min(1.0, max(0.0, ratio * g.bar_h / g.led_gap))
            delta = acos(cos_mag)
            a = pi + (1 if offset_sign >= 0 else -1) * delta
            yaw = a - k * pi / 2.0
        else:
            yaw = yaw_override
            a = yaw + k * pi / 2.0
        cz = g.f * g.bar_h / max(1e-6, det["h"])
        cx = (det["cx"] - g.cx) * cz / g.f
        cy = (det["cy"] - g.cy) * cz / g.f
        X = cx - g.radius * sin(a)
        Y = cy - (g.height_offset if k % 2 == 0 else -g.height_offset)
        Z = cz - g.radius * cos(a)
        self.x = np.array([X, Y, Z, 0.0, 0.0, 0.0, yaw, omega], dtype=float)
        self.P = np.diag([0.04 ** 2, 0.04 ** 2, 0.06 ** 2,
                          0.5 ** 2, 0.5 ** 2, 0.8 ** 2,
                          0.20 ** 2, 2.0 ** 2])
        self.initialized = True
        return self.x

    # ---------------------------------------------------------------- predict
    def predict(self, dt: Optional[float] = None):
        if not self.initialized:
            return
        if dt is None:
            dt = self.cfg.dt
        F = np.eye(8)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F[6, 7] = dt
        x = self.x
        self.x = F @ x
        Q = np.zeros((8, 8))
        q = self.cfg.q_trans
        for i in (0, 1, 2):
            Q[i, i] += q * dt ** 3 / 3.0
            Q[i, i + 3] += q * dt ** 2 / 2.0
            Q[i + 3, i] += q * dt ** 2 / 2.0
            Q[i + 3, i + 3] += q * dt
        qa = self.cfg.q_alpha
        Q[6, 6] += qa * dt ** 3 / 3.0
        Q[6, 7] += qa * dt ** 2 / 2.0
        Q[7, 6] += qa * dt ** 2 / 2.0
        Q[7, 7] += qa * dt
        self.P = F @ self.P @ F.T + Q

    # ----------------------------------------------------------------- update
    def associate(self, dets):
        if not dets:
            return []
        pred = []
        facing = []
        for k in range(4):
            z, fc = self.measurement(self.x, k)
            pred.append(z)
            facing.append(fc)
        pred = np.asarray(pred)
        C = np.zeros((len(dets), 4))
        for i, d in enumerate(dets):
            for k in range(4):
                du = (d["cx"] - pred[k, 0]) / self.cfg.assoc_sigma_u
                dv = (d["cy"] - pred[k, 1]) / self.cfg.assoc_sigma_v
                dh = (d["h"] - pred[k, 2]) / self.cfg.assoc_sigma_h
                dg = (d["gap"] - pred[k, 3]) / self.cfg.assoc_sigma_gap
                # Only reject plates whose face clearly points away.  Plates
                # emerging at the silhouette (cos a ~= 0) are already visible
                # to the detector, so they must not be gated out of the update.
                pen = 500.0 * max(0.0, facing[k] - 0.10) ** 2
                C[i, k] = du * du + dv * dv + dh * dh + dg * dg + pen
        ri, cj = linear_sum_assignment(C)
        pairs = []
        for i, k in zip(ri, cj):
            if C[i, k] < 100.0:  # coarse gate before the proper NIS test
                pairs.append((i, int(k)))
        return pairs

    def update(self, dets):
        if not self.initialized or not dets:
            return 0
        pairs = self.associate(dets)
        n_upd = 0
        R = np.diag([self.cfg.sigma_u ** 2,
                     self.cfg.sigma_v ** 2,
                     self.cfg.sigma_h ** 2,
                     self.cfg.sigma_gap ** 2])
        for i, k in pairs:
            d = dets[i]
            z = np.array([d["cx"], d["cy"], d["h"], d["gap"]], dtype=float)
            zp, _ = self.measurement(self.x, k)
            H = self._jacobian(self.x, k)
            S = H @ self.P @ H.T + R
            try:
                Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                continue
            r = z - zp
            nis = float(r @ Sinv @ r)
            self.last_nis = nis
            if nis > self.cfg.gate_chi2:
                continue
            K = self.P @ H.T @ Sinv
            self.x = self.x + K @ r
            IKH = np.eye(8) - K @ H
            self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
            self.updates += 1
            n_upd += 1
        if n_upd < len(dets):
            self.misses += len(dets) - n_upd
        return n_upd

    # --------------------------------------------------------------- geometry
    def project(self, dt: float = 0.0, with_box: bool = True):
        x = self.x
        X = x[0] + x[3] * dt
        Y = x[1] + x[4] * dt
        Z = x[2] + x[5] * dt
        yaw = x[6] + x[7] * dt
        g = self.g.copy()
        g.cx_world, g.cy_world, g.cz = X, Y, Z
        # Do not let the nominal centre leak into render visibility predicates.
        return project_plates(g, yaw, with_box=with_box)

    def predict_state(self, dt: float = 0.1):
        x = self.x
        out = x.copy()
        out[0] += x[3] * dt
        out[1] += x[4] * dt
        out[2] += x[5] * dt
        out[6] += x[7] * dt
        return out
