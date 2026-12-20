#!/usr/bin/env python3
"""Run the armor detector on one still test image.

This is the lightweight CMake demo target; the full EKF tracking/render
pipeline is in render_task2.py and needs the original videos.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2  # noqa: E402
from armor_ekf.detection import (  # noqa: E402
    brighten_for_display,
    detect_armors,
    draw_detections,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=os.path.join(ROOT, "test_images", "video0_frame00600.jpg"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "still_demo.jpg"))
    ap.add_argument("--roi", nargs=4, type=int, default=[0, 300, 1440, 700],
                    metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--gamma", type=float, default=0.55)
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read image: {args.image}")
    detections = detect_armors(image, roi=tuple(args.roi))
    vis = brighten_for_display(image, gamma=args.gamma)
    vis = draw_detections(vis, detections, color=(40, 255, 40), thickness=3,
                          labels=[f"ARMOR {i}" for i in range(len(detections))])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, vis, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"{args.image}: detected {len(detections)} armor plate(s); wrote {args.out}")
    for i, d in enumerate(detections):
        print(f"  ARMOR {i}: box=({d.x1:.1f},{d.y1:.1f})-({d.x2:.1f},{d.y2:.1f}) "
              f"gap={d.bar_gap:.1f}px h={d.bar_height:.1f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
