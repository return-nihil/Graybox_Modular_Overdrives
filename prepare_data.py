import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from dataset import knob_settings


def polarity(dry, wets, start, length):
    """Sign of the largest tap of the linear impulse response from the dry input to the recordings."""
    x = dry[start:start + length].astype(np.float64)
    nfft = 1 << (2 * length - 1).bit_length()
    X = np.fft.rfft(x, nfft)
    sxy = sum(np.fft.rfft(w[start:start + length].astype(np.float64), nfft) * np.conj(X) for w in wets)
    h = np.fft.irfft(sxy / (np.abs(X) ** 2 + 1e-3 * np.mean(np.abs(X) ** 2)), nfft)
    taps = np.concatenate([h[-256:], h[:257]])
    return 1 if taps[np.argmax(np.abs(taps))] > 0 else -1


def fold_split(d, segment, order, fold):
    """Segments in random order, cut into blocks: fold k trains and validates on the blocks from k on, tests on the
    others. Chunks whose pre-roll holds audio of a later split (train < val < test) are excluded."""
    blocks = np.array_split(order, d["folds"])
    width = round(d["trainval_fraction"] * d["folds"])
    window = np.concatenate([blocks[(fold + j) % d["folds"]] for j in range(width)])
    n_val = round(d["val_fraction"] * len(window))
    by_segment = np.full(len(order), "test", dtype=object)
    by_segment[window[n_val:]] = "train"
    by_segment[window[:n_val]] = "val"
    split = by_segment[segment]

    rank = np.select([split == "train", split == "val"], [0, 1], 2)
    sees_later = np.zeros(len(split), dtype=bool)
    for k in range(1, -(-d["pre_roll"] // d["chunk_size"]) + 1):
        sees_later[k:] |= rank[:-k] > rank[k:]
    split[sees_later] = "excluded"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--pedal")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    d, pedal = cfg["data"], args.pedal or cfg["pedal"]
    chunk, pre = d["chunk_size"], d["pre_roll"]

    settings = knob_settings(cfg)
    files = [d["recordings"].format(pedal=pedal, gain=g, tone=t) for g, t in settings]
    dry, sr = sf.read(d["dry_wav"], dtype="float32")
    length = min([len(dry)] + [sf.info(f).frames for f in files])
    lowest_gain = [f for (g, _), f in zip(settings, files) if g == settings[0][0]]
    wets = [sf.read(f, dtype="float32")[0] for f in tqdm(lowest_gain, desc="recordings at the lowest gain")]
    sign = polarity(dry, wets, pre, min(10 * sr, length - pre))

    n = (length - pre) // chunk
    segment = np.arange(n) // round(d["segment_seconds"] * sr / chunk)
    order = np.random.default_rng(d["seed"]).permutation(segment[-1] + 1)
    table = pd.DataFrame({"start": pre + chunk * np.arange(n), "segment": segment,
                          **{f"fold{k}": fold_split(d, segment, order, k) for k in range(d["folds"])}})

    out = Path(d["index_dir"])
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"{pedal}.csv", index=False)
    (out / f"{pedal}.json").write_text(json.dumps({"sr": sr, "polarity": sign}))
    print(f"{pedal}: {n} chunks, polarity {sign:+d} -> {out}/{pedal}.csv")


if __name__ == "__main__":
    main()
