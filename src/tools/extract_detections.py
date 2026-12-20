"""Extract per-frame armor detections from both source videos.

Runs the blue-LED detector on every frame in parallel chunks and stores a
pickle/JSON record that the tracking experiments reuse.  The source videos
are 150 fps; all timing calculations use the container FPS.
"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from armor_ekf.detection import detect_armors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "test_videos")
VIDEOS = [
    "2026-12-09_23-27-42_1796830062206667_0000_g1.avi",
    "2026-12-09_23-25-54_1796829954202061_0000_g1.avi",
]
ROI = (0, 300, 1440, 700)


def process_chunk(args):
    vi, start, end, path = args
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for f in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect_armors(frame, roi=ROI)
        rec = []
        for d in dets:
            rec.append(dict(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                            cx=d.cx, cy=d.cy, gap=d.bar_gap, h=d.bar_height,
                            score=d.score))
        out.append((f, rec))
    cap.release()
    return vi, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--out", type=str, default=os.path.join(ROOT, "data", "detections.pkl"))
    ap.add_argument("--video-dir", type=str, default=BASE)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    vids = [args.video] if args.video >= 0 else [0, 1]
    t0 = time.time()
    all_data = {}
    for vi in vids:
        path = os.path.join(args.video_dir, VIDEOS[vi])
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        tasks = [(vi, s, min(n, s + args.chunk), path) for s in range(0, n, args.chunk)]
        recs = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for _, chunk in ex.map(process_chunk, tasks):
                recs.extend(chunk)
        recs.sort(key=lambda x: x[0])
        all_data[vi] = dict(name=VIDEOS[vi], fps=fps, frames=n, records=recs)
        n_det = sum(len(r) for _, r in recs)
        empties = sum(1 for _, r in recs if not r)
        print(f"video {vi}: {len(recs)}/{n} frames, {n_det} detections, "
              f"{empties} empty frames, {time.time()-t0:.1f}s")
    with open(args.out, "wb") as fh:
        pickle.dump(all_data, fh)
    print("saved", args.out, f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
