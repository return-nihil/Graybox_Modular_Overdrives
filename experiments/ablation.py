import itertools
import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dataset import ChunkDataset, Recordings
from eval import evaluate, pooled
from experiments.protocol import setup, single_split
from models import Graybox
from train import fit
from utils import seed_all


def effects(results, modules):
    """Eq. (28): relative change (%) of the test error when a module is added to each combination of the others."""
    err = {frozenset(m for m in modules if r[m]): r for _, r in results.iterrows()}
    return pd.DataFrame([{"module": m, "added_to": err[s]["variant"],
                          **{k: 100 * (err[s | {m}][k] - err[s][k]) / err[s][k] for k in ("mrstft", "esr")}}
                         for m in modules for s in err if m not in s])


def main():
    _, cfg, root = setup("ablation")
    a = cfg["experiments"]["ablation"]
    cfg["training"].update(a["training"])
    seed, device = cfg["training"]["seed"], torch.device(cfg["training"]["device"])
    rec = Recordings(cfg, cfg["pedal"])
    split = single_split(rec, cfg)
    n = round(a["train_fraction"] * len(split["train"]))
    subset = np.sort(np.random.default_rng(cfg["data"]["seed"]).permutation(split["train"])[:n])
    train_ds, val_ds = ChunkDataset(rec, subset, cfg), ChunkDataset(rec, split["val"], cfg)

    modules, rows = a["modules"], []
    variants = [v for r in range(len(modules) + 1) for v in itertools.combinations(modules, r)]
    for variant in tqdm(variants, desc="variants"):
        name = "+".join(variant) or "core"
        run_dir = root / name
        if not (run_dir / "test.json").exists():
            seed_all(seed)
            model = fit(cfg, Graybox(rec.sr, cfg["graybox"], variant), train_ds, val_ds, run_dir, seed)
            test = pooled(evaluate(cfg, model, rec, split["test"], device).values())
            (run_dir / "test.json").write_text(json.dumps(test, indent=2))
        rows.append({"variant": name, **{m: m in variant for m in modules},
                     **json.loads((run_dir / "test.json").read_text())})

    results = pd.DataFrame(rows)
    results.to_csv(root / "results.csv", index=False)
    effects(results, modules).to_csv(root / "effects.csv", index=False)
    print(f"{len(results)} variants -> {root}/results.csv, effects.csv")


if __name__ == "__main__":
    main()
