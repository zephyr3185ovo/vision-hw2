#!/usr/bin/env python3
"""Environment and submission-package self check."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    print("Submission root:", ROOT)
    try:
        import cv2
        import numpy as np
        import scipy
    except Exception as exc:
        print("Missing dependency:", exc)
        return 1
    print("Python:", sys.version.split()[0])
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)
    print("SciPy:", scipy.__version__)

    required = [
        "CMakeLists.txt",
        "README.md",
        "src/armor_ekf/detection.py",
        "src/armor_ekf/model.py",
        "src/armor_ekf/ekf.py",
        "src/armor_ekf/pipeline.py",
        "src/tools/render_task2.py",
        "test_images/video0_frame00600.jpg",
        "results/preview_grid.jpg",
        "results/metrics.json",
    ]
    missing = [p for p in required if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        print("Missing required files:")
        for p in missing:
            print("  -", p)
        return 1
    print("All required submission files are present.")
    has_videos = all(os.path.exists(os.path.join(ROOT, "test_videos", n)) for n in [
        "2026-12-09_23-27-42_1796830062206667_0000_g1.avi",
        "2026-12-09_23-25-54_1796829954202061_0000_g1.avi",
    ])
    print("Original videos present in test_videos/:", "yes" if has_videos else "no (only needed for full re-render)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
