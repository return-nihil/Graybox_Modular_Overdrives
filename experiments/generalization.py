import json
import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
from tqdm import tqdm

from dataset import ChunkDataset, Recordings
from eval import evaluate, pooled
from experiments.protocol import setup, single_split
from models import build_model
from train import fit
from utils import seed_all


def repeat(n, target, seed):
    """Indices of n items tiled up to target; the last, incomplete copy is a random subset."""
    return np.concatenate([np.tile(np.arange(n), target // n), np.random.default_rng(seed).permutation(n)[:target % n]])


def options(ap):
    ap.add_argument("--model")
    ap.add_argument("--grids", help="e.g. 8-B,36 (default: all)")


def main():
    args, cfg, root = setup("generalization", options)
    cfg["model"] = args.model or cfg["model"]
    seed, device = cfg["training"]["seed"], torch.device(cfg["training"]["device"])
    rec = Recordings(cfg, cfg["pedal"])
    split = single_split(rec, cfg)
    reduced = {name: [tuple(s) for s in grid] for name, grid in cfg["experiments"]["generalization"]["grids"].items()}
    grids = {**reduced, "36": rec.settings}
    # settings the metrics are pooled over: every setting, those held out by each grid, those no grid trains on
    groups = {"all": rec.settings, **{f"held-out {g}": [s for s in rec.settings if s not in grid]
                                      for g, grid in reduced.items()},
              "common": [s for s in rec.settings if not any(s in grid for grid in reduced.values())]}
    # every grid trains for as many items per epoch as the 36 settings: the training chunks topped up with unused
    # audio, then repeated if that is not enough
    target = len(split["train"]) * len(rec.settings)

    for name in tqdm(args.grids.split(",") if args.grids else grids, desc="grids"):
        run_dir = root / name / cfg["model"]
        if (run_dir / "test.json").exists():
            continue
        ks = [k for k, s in enumerate(rec.settings) if s in grids[name]]
        extra = split["unused"][:math.ceil(target / len(ks)) - len(split["train"])]
        train_ds = ChunkDataset(rec, np.concatenate([split["train"], extra]), cfg, ks)
        if len(train_ds) < target:
            train_ds = Subset(train_ds, repeat(len(train_ds), target, cfg["data"]["seed"]).tolist())
        seed_all(seed)
        model = fit(cfg, build_model(cfg, rec.sr), train_ds, ChunkDataset(rec, split["val"], cfg, ks), run_dir, seed)
        parts = evaluate(cfg, model, rec, split["test"], device)
        by_knob = {s: pooled([p]) for s, p in parts.items()}
        pd.DataFrame([{"gain": g, "tone": t, "trained": (g, t) in grids[name], **m}
                      for (g, t), m in by_knob.items()]).to_csv(run_dir / "test_by_knob.csv", index=False)
        # pooled over all test chunks of the group, and mean of the per-setting values (reported in the paper)
        test = {group: {**pooled([parts[s] for s in settings]),
                        **{f"mean_{k}": float(np.mean([by_knob[s][k] for s in settings])) for k in ("esr", "mrstft")}}
                for group, settings in groups.items() if name == "36" or group in ("all", "common", f"held-out {name}")}
        (run_dir / "test.json").write_text(json.dumps(test, indent=2))

    rows = [{"model": cfg["model"], "grid": name, "settings": group, "n_settings": len(groups[group]), **m}
            for name in grids if (root / name / cfg["model"] / "test.json").exists()
            for group, m in json.loads((root / name / cfg["model"] / "test.json").read_text()).items()]
    path = root / f"summary_{cfg['model']}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
