#!/usr/bin/env python3
"""End-to-end renderer for Task 2: armor detection + EKF + 0.1 s prediction.

Outputs:
  outputs/video{0,1}_armor_ekf.mp4  annotated H.264 videos
  outputs/preview_video*_f*.jpg    selected full-resolution frames
  outputs/metrics.json             tracking / prediction validation metrics
  outputs/tracks_video*.csv        EKF state history
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from math import cos, degrees, pi, sin

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from armor_ekf.model import TurretGeometry, project_plates  # noqa: E402
from armor_ekf.pipeline import track_records, prediction_validation  # noqa: E402

GREEN = (40, 255, 40)
RED = (30, 30, 255)
CYAN = (255, 220, 30)


def gamma_lut(gamma: float) -> np.ndarray:
    return np.array([min(255, int((i / 255.0) ** gamma * 255)) for i in range(256)],
                    dtype=np.uint8)


def project_state(state: np.ndarray, g: TurretGeometry, dt: float):
    gg = g.copy()
    gg.cx_world = state[0] + state[3] * dt
    gg.cy_world = state[1] + state[4] * dt
    gg.cz = state[2] + state[5] * dt
    yaw = state[6] + state[7] * dt
    return project_plates(gg, yaw, with_box=True)


def draw_panel(frame, idx, nframes, fps, det_count, matched, nis, state):
    overlay = frame.copy()
    x1, y1, x2, y2 = 14, 14, 720, 192
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "TASK 2  ARMOR DETECTION + EKF WHOLE-VEHICLE TRACKING",
                (30, 42), font, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (32, 56), (58, 74), GREEN, 3)
    cv2.putText(frame, "Detected armor plates (current frame)", (70, 72), font, 0.52,
                GREEN, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (32, 86), (58, 104), RED, 3)
    cv2.putText(frame, "EKF predicted plate positions at +0.1 s", (70, 102), font, 0.52,
                RED, 1, cv2.LINE_AA)
    t = idx / fps
    cv2.putText(frame, f"frame {idx:05d}/{nframes - 1:05d}   t={t:6.3f}s   fps={fps:.0f}",
                (30, 128), font, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(frame, f"detections={det_count}   updates={matched}   NIS={nis:.2f}" if np.isfinite(nis)
                else f"detections={det_count}   updates={matched}   NIS=--",
                (30, 152), font, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
    yaw_deg = (degrees(state[6]) + 180.0) % 360.0 - 180.0
    cv2.putText(frame,
                f"EKF: X={state[0]:5.2f}m  Z={state[2]:5.2f}m  yaw={yaw_deg:7.1f}deg  "
                f"omega={state[7]:6.2f}rad/s",
                (30, 176), font, 0.52, CYAN, 1, cv2.LINE_AA)
    return frame


def render_one(vi: int, item: dict, out_dir: str, video_dir: str,
               gamma: float = 0.5, preview_frames=(300, 600, 900, 1800),
               crf: int = 20):
    records = item["records"]
    fps = float(item.get("fps", 150.0))
    n = len(records)
    g = TurretGeometry()
    t0 = time.time()
    res = track_records(records, g, fps=fps)
    pv = prediction_validation(records, res, g)
    metrics = dict(video=item["name"], **res.metrics, prediction_validation=pv)
    print(f"[video{vi}] tracking done in {time.time() - t0:.2f}s: "
          f"init={res.init_side} updates={metrics['accepted_updates']}/{metrics['detections']} "
          f"loss_frames={metrics['loss_frames']} meanNIS={metrics['mean_nis']:.2f}")
    print(f"[video{vi}] prediction validation: {pv}")

    # CSV state history
    csv_path = os.path.join(out_dir, f"tracks_video{vi}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "X", "Y", "Z", "vX", "vY", "vZ",
                    "yaw_rad", "omega_rad_s", "det_count", "matched_count", "nis"])
        for i in range(n):
            x = res.states[i]
            w.writerow([i, f"{i / fps:.6f}", *[f"{v:.6f}" for v in x],
                        int(res.det_counts[i]), int(res.matched_counts[i]),
                        "" if not np.isfinite(res.nis[i]) else f"{res.nis[i]:.4f}"])

    cap = cv2.VideoCapture(os.path.join(video_dir, item["name"]))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {item['name']}")
    out_mp4 = os.path.join(out_dir, f"video{vi}_armor_ekf.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-pix_fmt", "bgr24", "-s", "1440x1080", "-r", f"{fps}", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    lut = gamma_lut(gamma)
    preview_set = set(preview_frames)
    t0 = time.time()
    for i, (frame_no, dets) in enumerate(records):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"video{vi}: failed reading frame {frame_no}")
        frame = cv2.LUT(frame, lut)
        # Current detections: green boxes.
        for d in dets:
            p1 = (int(round(d["x1"])) - 2, int(round(d["y1"])) - 2)
            p2 = (int(round(d["x2"])) + 2, int(round(d["y2"])) + 2)
            cv2.rectangle(frame, p1, p2, GREEN, 3, cv2.LINE_AA)
        # EKF prediction 0.1 s ahead: for each detected plate, find the
        # corresponding physical plate index in the current whole-vehicle
        # model, then draw that same plate's box after 0.1 s in red.
        s = res.states[i]
        cur = project_state(s, g, 0.0)
        pred = {p["idx"]: p for p in project_state(s, g, 0.1)}
        for d in dets:
            p = min(cur, key=lambda q: (q["u"] - d["cx"]) ** 2 + (q["v"] - d["cy"]) ** 2)
            pp = pred[p["idx"]]
            x1, y1, x2, y2 = pp["box"]
            p1 = (int(round(x1)), int(round(y1)))
            p2 = (int(round(x2)), int(round(y2)))
            cv2.rectangle(frame, p1, p2, RED, 3, cv2.LINE_AA)
            cv2.putText(frame, "+0.1s", (p1[0], max(14, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, RED, 1, cv2.LINE_AA)
        frame = draw_panel(frame, i, n, fps, int(len(dets)), int(res.matched_counts[i]),
                           float(res.nis[i]), s)
        proc.stdin.write(frame.tobytes())
        if i in preview_set:
            cv2.imwrite(os.path.join(out_dir, f"preview_video{vi}_f{i:05d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 94])
        if i and i % 1000 == 0:
            print(f"[video{vi}] rendered {i}/{n} frames ({time.time() - t0:.1f}s)")
    proc.stdin.close()
    rc = proc.wait()
    cap.release()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed for video{vi} (exit {rc})")
    print(f"[video{vi}] wrote {out_mp4} ({os.path.getsize(out_mp4) / 1e6:.1f} MB)")
    return metrics, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "detections.pkl"))
    ap.add_argument("--video-dir", default=os.path.join(ROOT, "test_videos"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--only", type=int, default=-1)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.data, "rb") as f:
        data = pickle.load(f)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    all_metrics = []
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            try:
                all_metrics = json.load(f)
            except Exception:
                all_metrics = []
    for vi in (0, 1):
        if args.only >= 0 and vi != args.only:
            continue
        metrics, _ = render_one(vi, data[vi], args.out_dir, args.video_dir,
                                gamma=args.gamma, crf=args.crf)
        metrics["video_index"] = vi
        all_metrics = [m for m in all_metrics if m.get("video_index") != vi
                       and m.get("video") != metrics["video"]]
        all_metrics.append(metrics)
    all_metrics.sort(key=lambda m: m.get("video_index", 99))
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    print("metrics ->", metrics_path)


if __name__ == "__main__":
    main()
