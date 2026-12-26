import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def knob_settings(cfg):
    p = cfg["data"]["knob_positions"]
    return [(g, t) for g in p for t in p]


class Recordings:
    """Dry input, pedal outputs at every knob setting (polarity applied) and chunk table of a pedal."""

    def __init__(self, cfg, pedal):
        d = cfg["data"]
        info = json.loads((Path(d["index_dir"]) / f"{pedal}.json").read_text())
        self.chunks = pd.read_csv(Path(d["index_dir"]) / f"{pedal}.csv")
        self.sr, self.settings = info["sr"], knob_settings(cfg)
        self.knobs = torch.tensor(np.array(self.settings) / max(d["knob_positions"]), dtype=torch.float32)
        n = int(self.chunks.start.iloc[-1]) + d["chunk_size"]
        self.dry = sf.read(d["dry_wav"], frames=n, dtype="float32")[0]
        self.wet = np.empty((len(self.settings), n), dtype=np.float32)
        for k, (g, t) in enumerate(tqdm(self.settings, desc=f"loading {pedal}")):
            wav = d["recordings"].format(pedal=pedal, gain=g, tone=t)
            self.wet[k] = info["polarity"] * sf.read(wav, frames=n, dtype="float32")[0]

    def starts(self, fold, split):
        return self.chunks.start[self.chunks[f"fold{fold}"] == split].to_numpy()


class ChunkDataset(Dataset):
    """(chunk, knob setting) -> input [pre_roll + chunk], target [chunk], knobs [2] in [0, 1]"""

    def __init__(self, rec, starts, cfg, settings=None):
        self.rec, self.pre, self.size = rec, cfg["data"]["pre_roll"], cfg["data"]["chunk_size"]
        self.items = [(s, k) for s in starts for k in (settings or range(len(rec.settings)))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s, k = self.items[i]
        x = torch.from_numpy(self.rec.dry[s - self.pre:s + self.size])
        return x, torch.from_numpy(self.rec.wet[k, s:s + self.size]), self.rec.knobs[k]
