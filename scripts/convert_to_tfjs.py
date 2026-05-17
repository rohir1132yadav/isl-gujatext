"""Convert the trained Keras model to TensorFlow.js format.

Outputs:
  <out>/model.json
  <out>/group1-shard1ofN.bin
  <out>/labels.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import tensorflowjs as tfjs
import tensorflow as tf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keras", required=True, help="Path to the .keras model file.")
    ap.add_argument("--labels", required=True, help="Path to labels.json from training.")
    ap.add_argument("--out", required=True, help="Output directory for tfjs model.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(args.keras)
    tfjs.converters.save_keras_model(model, str(out_dir))

    shutil.copyfile(args.labels, out_dir / "labels.json")
    files = sorted(p.name for p in out_dir.iterdir())
    print(f"Wrote {len(files)} files to {out_dir}:")
    for f in files:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
