"""Rewrite a Keras 3 / TFJS layers-model JSON so it loads in @tensorflow/tfjs.

Issue: TFJS' Keras 2 layer parser does not understand the Keras 3
InputLayer (`batch_shape`) or the new Dense-layer `inbound_nodes` shape.
This script:

1. Renames `batch_shape` -> `batch_input_shape` on InputLayer.
2. Converts the model from "Functional" to "Sequential" (our network is
   linear, so this is safe and side-steps the inbound_nodes format).
3. Strips the Keras 3-only `inbound_nodes` and any extra fields TFJS
   doesn't recognise.
4. Adds top-level `keras_version` so TFJS' layer factory loads the correct
   schema.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


KERAS3_ONLY_INPUTLAYER_KEYS = {"batch_shape", "ragged", "optional"}
KERAS3_ONLY_DENSE_KEYS: set[str] = set()  # Dense fields are mostly fine
KERAS3_LAYER_TOP_KEYS_TO_DROP = {"inbound_nodes"}


def fix_input_layer(layer: dict) -> dict:
    cfg = dict(layer["config"])
    if "batch_shape" in cfg and "batch_input_shape" not in cfg:
        cfg["batch_input_shape"] = cfg.pop("batch_shape")
    for k in KERAS3_ONLY_INPUTLAYER_KEYS:
        cfg.pop(k, None)
    layer = dict(layer)
    layer["config"] = cfg
    for k in KERAS3_LAYER_TOP_KEYS_TO_DROP:
        layer.pop(k, None)
    return layer


def _normalise_regularizer(value):
    """TFJS understands {'class_name': 'L1L2', 'config': {'l1': 0.0, 'l2': X}}
    or null. Keras 3 emits {'module': 'keras.regularizers', 'class_name': 'L2',
    'config': {'l2': X}, 'registered_name': null} which TFJS doesn't recognise.
    """
    if not isinstance(value, dict):
        return value
    cls = value.get("class_name")
    cfg = value.get("config", {}) or {}
    if cls in ("L2", "l2"):
        return {"class_name": "L1L2", "config": {"l1": 0.0, "l2": cfg.get("l2", 0.0)}}
    if cls in ("L1", "l1"):
        return {"class_name": "L1L2", "config": {"l1": cfg.get("l1", 0.0), "l2": 0.0}}
    if cls in ("L1L2", "l1_l2"):
        return {"class_name": "L1L2", "config": {"l1": cfg.get("l1", 0.0), "l2": cfg.get("l2", 0.0)}}
    return value


def _normalise_initializer(value):
    """Strip Keras 3 'module' / 'registered_name' so TFJS recognises common
    initializers like GlorotUniform / Zeros."""
    if not isinstance(value, dict):
        return value
    return {"class_name": value.get("class_name"), "config": value.get("config", {}) or {}}


def fix_other_layer(layer: dict) -> dict:
    layer = copy.deepcopy(layer)
    cfg = layer.get("config", {})
    cfg.pop("seed", None)
    for reg_key in ("kernel_regularizer", "bias_regularizer", "activity_regularizer"):
        if reg_key in cfg:
            cfg[reg_key] = _normalise_regularizer(cfg[reg_key])
    for init_key in ("kernel_initializer", "bias_initializer"):
        if init_key in cfg:
            cfg[init_key] = _normalise_initializer(cfg[init_key])
    for k in KERAS3_LAYER_TOP_KEYS_TO_DROP:
        layer.pop(k, None)
    return layer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input model.json")
    ap.add_argument("--out", required=True, help="Output model.json")
    args = ap.parse_args()

    model = json.loads(Path(args.inp).read_text())
    topo = model["modelTopology"]
    cfg = topo["model_config"]

    layers = cfg["config"]["layers"]
    new_layers: list[dict] = []
    for layer in layers:
        if layer["class_name"] == "InputLayer":
            new_layers.append(fix_input_layer(layer))
        else:
            new_layers.append(fix_other_layer(layer))

    new_model_config = {
        "class_name": "Sequential",
        "config": {
            "name": cfg["config"].get("name", "isl_mlp"),
            "layers": new_layers,
        },
    }

    topo["model_config"] = new_model_config
    topo.setdefault("keras_version", "2.15.0")
    topo.setdefault("backend", "tensorflow")

    Path(args.out).write_text(json.dumps(model, indent=None))
    print(f"Rewrote {args.inp} -> {args.out}  ({len(new_layers)} layers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
