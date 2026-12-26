import json

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ChunkDataset, Recordings
from losses import StandardMRSTFT
from models import build_model
from utils import setup


@torch.no_grad()
def sums(model, ds, mrstft, batch_size, device):
    err, sig, comps = 0.0, 0.0, 0.0
    for x, y, knobs in DataLoader(ds, batch_size=batch_size):
        x, y, knobs = x.to(device), y.to(device), knobs.to(device)
        e = model(x, knobs[:, 0], knobs[:, 1])[0][..., -y.shape[-1]:]
        err += (e - y).pow(2).sum(-1).double().sum().item()
        sig += y.pow(2).sum(-1).double().sum().item()
        comps = comps + mrstft.components(e, y).double().sum(0)
    return err, sig, comps


def main():
    cfg, run_dir = setup(new_run=False)
    device = torch.device(cfg["training"]["device"])
    rec = Recordings(cfg, cfg["pedal"])
    model = build_model(cfg, rec.sr)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    mrstft = StandardMRSTFT().to(device)
    starts = rec.starts(cfg["fold"], "test")

    rows, total = [], [0.0, 0.0, 0.0]
    for k, (g, t) in enumerate(tqdm(rec.settings, desc="test")):
        ds = ChunkDataset(rec, starts, cfg, [k])
        err, sig, comps = sums(model, ds, mrstft, cfg["training"]["batch_size"], device)
        rows.append({"gain": g, "tone": t, "esr": err / sig, "mrstft": StandardMRSTFT.pool(comps).item()})
        total = [total[0] + err, total[1] + sig, total[2] + comps]
    test = {"esr": total[0] / total[1], "mrstft": StandardMRSTFT.pool(total[2]).item()}

    pd.DataFrame(rows).to_csv(run_dir / "test_by_knob.csv", index=False)
    (run_dir / "test.json").write_text(json.dumps(test, indent=2))
    print(f"{cfg['model']} | {cfg['pedal']} fold {cfg['fold']} | test ESR {test['esr']:.5f} | "
          f"MR-STFT {test['mrstft']:.5f}")


if __name__ == "__main__":
    main()
