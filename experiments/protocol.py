import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


def setup(study, add_args=None):
    """Config with the training schedule of the studies, and the study folder runs/<run>/<pedal>/<study>."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--pedal")
    ap.add_argument("--device")
    ap.add_argument("--run", default=datetime.now().strftime("%Y-%m-%d_%H-%M"))
    if add_args:
        add_args(ap)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["pedal"] = args.pedal or cfg["pedal"]
    cfg["training"].update(cfg["experiments"]["training"])
    cfg["training"]["device"] = args.device or cfg["training"]["device"]
    return args, cfg, Path(cfg["output_root"]) / args.run / cfg["pedal"] / study


def single_split(rec, cfg):
    """Chunk starts of the single split: the first `fraction` of the 1.024-s segments, in the random order of the folds,
    divided into validation, test and training segments; the chunks of the remaining segments ("unused") in the
    same order."""
    c = cfg["experiments"]["split"]
    segment, start = rec.chunks.segment.to_numpy(), rec.chunks.start.to_numpy()
    order = np.random.default_rng(cfg["data"]["seed"]).permutation(segment[-1] + 1)
    used = order[:round(c["fraction"] * len(order))]
    n_val, n_test = round(c["val_fraction"] * len(used)), round(c["test_fraction"] * len(used))
    split = {"val": used[:n_val], "test": used[n_val:n_val + n_test], "train": used[n_val + n_test:]}
    return {**{k: start[np.isin(segment, v)] for k, v in split.items()},
            "unused": np.concatenate([start[segment == i] for i in order[len(used):]])}
