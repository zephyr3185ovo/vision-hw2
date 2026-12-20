"""Whole-vehicle armor tracking pipeline used for both task videos."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .ekf import ArmorEKF, EKFConfig
from .model import TurretGeometry


@dataclass
class TrackResult:
    ekf: ArmorEKF
    states: np.ndarray          # (N, 8), state after the update at each frame
    pred_states: np.ndarray     # (N, 8), state predicted +0.1 s from each frame
    det_counts: np.ndarray      # number of detections per frame
    matched_counts: np.ndarray  # number of updated detections per frame
    nis: np.ndarray             # NIS of the last accepted update (NaN if none)
    loss_frames: np.ndarray     # detection frames with zero accepted updates
    init_side: str
    metrics: Dict[str, float]


def _run_candidate(records, geom, cfg, cand, frame_limit):
    ekf = ArmorEKF(geom, cfg)
    ekf.set_state(cand["state"], yaw_sigma=0.05, omega_sigma=0.2)
    nis = []
    updates = 0
    loss = 0
    last_frame = None
    for frame, dets in records[:frame_limit]:
        if last_frame is not None:
            ekf.predict((frame - last_frame) / 150.0)
        last_frame = frame
        n = ekf.update(dets) if dets else 0
        updates += n
        if dets and n > 0:
            nis.append(ekf.last_nis)
        elif dets:
            loss += 1
    mean_nis = float(np.mean(nis)) if nis else 1e9
    return (loss, -updates, mean_nis), ekf


def track_records(records: List, geom: Optional[TurretGeometry] = None,
                  cfg: Optional[EKFConfig] = None,
                  fps: float = 150.0, omega0: float = -7.4,
                  auto_init: bool = True, init_frames: int = 90
                  ) -> TrackResult:
    """Run the EKF over precomputed detections.

    If ``auto_init`` the two angle roots of the first detection are both
    evaluated for a short warm-up; the hypothesis with the fewest misses and
    lowest innovation is continued.  The first root is otherwise used.
    """
    geom = geom or TurretGeometry()
    cfg = cfg or EKFConfig()
    first = next((d for _, d in records if d), None)
    if first is None:
        raise ValueError("no detections in video")

    ekf = ArmorEKF(geom, cfg)
    cands = ekf.init_candidates(first[0], omega0)
    if not cands:
        ekf.init_from_detection(first[0], geom, omega0)
        side = "default"
    else:
        if auto_init:
            scored = []
            for cand in cands:
                score, _ = _run_candidate(records, geom, cfg, cand, init_frames)
                scored.append((score, cand))
            scored.sort(key=lambda item: item[0])
            best = scored[0][1]
        else:
            best = next((c for c in cands if c["side"] == "future"), cands[0])
        ekf.set_state(best["state"], yaw_sigma=0.05, omega_sigma=0.2)
        side = best["side"]

    n = len(records)
    states = np.zeros((n, 8))
    pred_states = np.zeros((n, 8))
    det_counts = np.zeros(n, dtype=int)
    matched_counts = np.zeros(n, dtype=int)
    nis = np.full(n, np.nan)
    loss_idx = []
    last_frame = None
    for i, (frame, dets) in enumerate(records):
        if last_frame is not None:
            ekf.predict((frame - last_frame) / fps)
        last_frame = frame
        nupd = ekf.update(dets) if dets else 0
        det_counts[i] = len(dets)
        matched_counts[i] = nupd
        if nupd > 0:
            nis[i] = ekf.last_nis
        elif dets:
            loss_idx.append(i)
        states[i] = ekf.x
        pred_states[i] = ekf.predict_state(0.1)
    loss_idx = np.asarray(loss_idx, dtype=int)
    accepted = nis[np.isfinite(nis)]
    frames_with_dets = int((det_counts > 0).sum())
    metrics = {
        "frames": int(n),
        "frames_with_detections": frames_with_dets,
        "detections": int(det_counts.sum()),
        "accepted_updates": int(matched_counts.sum()),
        "update_rate": float(matched_counts.sum() / max(1, det_counts.sum())),
        "frame_coverage": float((matched_counts > 0).sum() / max(1, frames_with_dets)),
        "loss_frames": int(len(loss_idx)),
        "mean_nis": float(accepted.mean()) if accepted.size else float("nan"),
        "p95_nis": float(np.percentile(accepted, 95)) if accepted.size else float("nan"),
        "final_center_m": [float(v) for v in ekf.x[:3]],
        "final_yaw_rad": float(ekf.x[6]),
        "final_omega_rad_s": float(ekf.x[7]),
        "init_side": side,
    }
    return TrackResult(ekf=ekf, states=states, pred_states=pred_states,
                       det_counts=det_counts, matched_counts=matched_counts,
                       nis=nis, loss_frames=loss_idx, init_side=side,
                       metrics=metrics)


def prediction_validation(records: List, result: TrackResult,
                          geom: TurretGeometry, horizon: int = 15,
                          min_facing: float = 0.55) -> Dict[str, float]:
    """Compare +0.1 s plate-centre predictions with detections 15 frames later.

    Only confident predicted-visible plates are scored and each actual
    detection is matched to the nearest predicted centre of the same height
    parity (low/even or high/odd).
    """
    from math import cos, pi
    from .model import project_plates

    errs = []
    for i in range(len(records) - horizon):
        x = result.states[i]
        g = geom.copy()
        g.cx_world, g.cy_world, g.cz = x[0] + x[3] * 0.1, x[1] + x[4] * 0.1, x[2] + x[5] * 0.1
        plates = project_plates(g, x[6] + x[7] * 0.1)
        preds = []
        for p in plates:
            a = x[6] + x[7] * 0.1 + p["idx"] * pi / 2
            if p["visible"] and cos(a) < -min_facing:
                preds.append(p)
        actual = records[i + horizon][1]
        if not preds or not actual:
            continue
        for p in preds:
            cand = [d for d in actual
                    if (d["cy"] < 440) == (p["idx"] % 2 == 1)]
            if not cand:
                continue
            d = min(cand, key=lambda d: (d["cx"] - p["u"]) ** 2 + (d["cy"] - p["v"]) ** 2)
            errs.append(float(np.hypot(d["cx"] - p["u"], d["cy"] - p["v"])))
    if not errs:
        return {"samples": 0}
    e = np.asarray(errs)
    return {
        "samples": int(e.size),
        "median_center_error_px": float(np.median(e)),
        "mean_center_error_px": float(e.mean()),
        "p90_center_error_px": float(np.percentile(e, 90)),
        "hit_rate_within_10px": float((e <= 10).mean()),
        "hit_rate_within_20px": float((e <= 20).mean()),
    }
