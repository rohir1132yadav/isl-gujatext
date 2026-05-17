"""Extract MediaPipe Hands landmarks from ISL alphabet images.

Reads images from a directory tree like:
    images/<class>/<file>.jpg
where <class> is a single letter folder (a-z; treated case-insensitively).

For each image with a detectable hand, writes a row to a CSV:
    label,f0,f1,...,f41
Features are 42 floats: 21 landmarks * (x, y), wrist-relative + max-abs normalized.
The same normalization is used at inference time in the browser.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def normalize_landmarks(lm_xy: np.ndarray) -> np.ndarray:
    """Wrist-relative + max-abs normalization.

    lm_xy: shape (21, 2), pixel coords (or any consistent unit).
    Returns: flat float vector of length 42.
    """
    base = lm_xy[0].copy()
    rel = lm_xy - base
    max_abs = np.max(np.abs(rel))
    if max_abs > 0:
        rel = rel / max_abs
    return rel.flatten().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="Root directory containing class subfolders.")
    ap.add_argument("--out", required=True, help="Output CSV path.")
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()

    root = Path(args.images)
    if not root.is_dir():
        print(f"images dir not found: {root}", file=sys.stderr)
        return 2

    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not class_dirs:
        print("no class subfolders found", file=sys.stderr)
        return 2

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=args.min_conf,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    detected = 0
    per_class: dict[str, int] = {}
    t0 = time.time()

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"f{i}" for i in range(42)]
        writer.writerow(header)

        for cdir in class_dirs:
            label = cdir.name.upper()
            files = sorted(
                p
                for p in cdir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            for img_path in files:
                total += 1
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                # MediaPipe Hands works best on >= ~256px inputs; upscale small images.
                h0, w0 = img.shape[:2]
                target = 320
                if max(h0, w0) < target:
                    scale = target / max(h0, w0)
                    img = cv2.resize(
                        img,
                        (int(round(w0 * scale)), int(round(h0 * scale))),
                        interpolation=cv2.INTER_CUBIC,
                    )
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                used_flip = False
                if not results.multi_hand_landmarks:
                    flipped = cv2.flip(rgb, 1)
                    results = hands.process(flipped)
                    used_flip = True
                    if not results.multi_hand_landmarks:
                        continue

                lm = results.multi_hand_landmarks[0].landmark
                h, w = img.shape[:2]
                if used_flip:
                    xy = np.array(
                        [[(1.0 - p.x) * w, p.y * h] for p in lm], dtype=np.float32
                    )
                else:
                    xy = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
                feat = normalize_landmarks(xy)
                writer.writerow([label] + [f"{v:.6f}" for v in feat.tolist()])
                detected += 1
                per_class[label] = per_class.get(label, 0) + 1

                if total % 500 == 0:
                    elapsed = time.time() - t0
                    rate = total / max(elapsed, 1e-3)
                    print(
                        f"[{total}] detected={detected} rate={rate:.1f}/s elapsed={elapsed:.0f}s",
                        flush=True,
                    )

    elapsed = time.time() - t0
    print(f"\nTotal images:    {total}")
    print(f"Detected hands:  {detected} ({100 * detected / max(total, 1):.1f}%)")
    print(f"Elapsed:         {elapsed:.0f}s")
    print("Per-class detection counts:")
    for k in sorted(per_class):
        print(f"  {k}: {per_class[k]}")
    print(f"\nCSV written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
