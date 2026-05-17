"""Extract MediaPipe landmarks ONLY from images where exactly one hand
is detected, so the resulting model is strictly single-hand.

Differs from extract_landmarks.py:
  * max_num_hands=2 during detection.
  * Image is rejected (skipped) if MediaPipe finds >= 2 hands.
  * If 1 hand is found, that hand's landmarks are used as before.

Output CSV format is identical: label,f0,...,f41.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def normalize_landmarks(lm_xy: np.ndarray) -> np.ndarray:
    base = lm_xy[0].copy()
    rel = lm_xy - base
    max_abs = np.max(np.abs(rel))
    if max_abs > 0:
        rel = rel / max_abs
    return rel.flatten().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()

    root = Path(args.images)
    if not root.is_dir():
        print(f"images dir not found: {root}", file=sys.stderr)
        return 2

    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=args.min_conf,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    one_hand = 0
    two_hand_rejected = 0
    no_hand = 0
    per_class: dict[str, int] = {}
    t0 = time.time()

    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"f{i}" for i in range(42)])

        for cdir in class_dirs:
            label = cdir.name.upper()
            files = sorted(
                p for p in cdir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            for img_path in files:
                total += 1
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h0, w0 = img.shape[:2]
                if max(h0, w0) < 320:
                    s = 320 / max(h0, w0)
                    img = cv2.resize(
                        img, (int(round(w0 * s)), int(round(h0 * s))),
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
                    no_hand += 1
                    continue

                if len(results.multi_hand_landmarks) >= 2:
                    two_hand_rejected += 1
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
                one_hand += 1
                per_class[label] = per_class.get(label, 0) + 1

                if total % 1000 == 0:
                    el = time.time() - t0
                    rate = total / max(el, 1e-3)
                    print(
                        f"[{total}] one={one_hand} two_rej={two_hand_rejected} "
                        f"none={no_hand} rate={rate:.1f}/s elapsed={el:.0f}s",
                        flush=True,
                    )

    el = time.time() - t0
    print(f"\nTotal images:           {total}")
    print(f"Single-hand kept:       {one_hand} ({100*one_hand/max(total,1):.1f}%)")
    print(f"Two-hand rejected:      {two_hand_rejected} ({100*two_hand_rejected/max(total,1):.1f}%)")
    print(f"No-hand skipped:        {no_hand} ({100*no_hand/max(total,1):.1f}%)")
    print(f"Elapsed:                {el:.0f}s")
    print("Per-class single-hand counts:")
    for k in sorted(per_class):
        print(f"  {k}: {per_class[k]}")
    print(f"\nCSV: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
