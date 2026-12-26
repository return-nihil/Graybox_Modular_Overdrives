import time
from collections import defaultdict

import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from dataset import ChunkDataset, Recordings
from losses import Loss
from models import build_model
from utils import n_params, seed_all, setup


class EpochShuffle(Sampler):
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def __iter__(self):
        return iter(torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist())

    def __len__(self):
        return self.n


def loader(ds, tc, sampler=None):
    return DataLoader(ds, batch_size=tc["batch_size"], sampler=sampler, num_workers=tc["workers"], pin_memory=True,
                      persistent_workers=True)


def train_epoch(model, data, loss_fn, opt, clip, device):
    model.train()
    sums, n = defaultdict(float), 0
    bar = tqdm(data, desc="train", leave=False)
    for x, y, knobs in bar:
        x, y, knobs = (v.to(device, non_blocking=True) for v in (x, y, knobs))
        est, reg = model(x, knobs[:, 0], knobs[:, 1])
        loss, terms = loss_fn(est, y, reg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        n += len(x)
        for k, v in terms.items():
            sums[k] += v.item() * len(x)
        bar.set_postfix(loss=f"{terms['loss'].item():.4f}")
    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def validate(model, data, loss_fn, device):
    """Audio terms pooled over the whole set, as on the test set."""
    model.eval()
    s, regs, n, batches, comps = defaultdict(float), defaultdict(float), 0, 0, 0.0
    for x, y, knobs in tqdm(data, desc="val", leave=False):
        x, y, knobs = (v.to(device, non_blocking=True) for v in (x, y, knobs))
        est, reg = model(x, knobs[:, 0], knobs[:, 1])
        e = est[..., -y.shape[-1]:]
        comps = comps + loss_fn.stft.components(e, y).double().sum(0)
        for k, v in {"abs_err": (e - y).abs().sum(), "abs": y.abs().sum(), "sq_err": (e - y).pow(2).sum(),
                     "sq": y.pow(2).sum(), "dc": (e.mean(-1) - y.mean(-1)).abs().sum()}.items():
            s[k] += v.item()
        for k, v in reg.items():
            regs[k] += v.item()
        n, batches = n + len(x), batches + 1
    samples = n * y.shape[-1]
    level = s["abs"] / samples + 1e-4
    m = {"time": s["abs_err"] / samples / level, "stft": loss_fn.stft.pool(comps).item(),
         "esr": s["sq_err"] / (s["sq"] + 1e-8), "dc": s["dc"] / n / level}
    loss = sum(loss_fn.w[k] * m[k] for k in loss_fn.AUDIO) + sum(loss_fn.w[k] * v / batches for k, v in regs.items())
    return {"loss": loss, **m}


def make_optimizer(model, tc):
    """Second-stage curve without weight decay; residual with its own learning rate and weight decay (last group,
    reset after the warm-up)."""
    res = list(model.residual.parameters()) if model.residual is not None else []
    free = [model.shaper.cp] if model.shaper is not None else []
    special = {id(p) for p in res + free}
    groups = [{"params": [p for p in model.parameters() if id(p) not in special]}]
    if free:
        groups.append({"params": free, "weight_decay": 0.0})
    if res:
        groups.append({"params": res, "lr": tc["lr"] * tc["residual_lr_scale"],
                       "weight_decay": tc["residual_weight_decay"]})
    return torch.optim.AdamW(groups, lr=tc["lr"], weight_decay=tc["weight_decay"])


def make_scheduler(opt, tc):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=tc["lr_factor"], patience=tc["lr_patience"],
                                                     min_lr=tc["min_lr"], threshold=tc["lr_threshold"],
                                                     threshold_mode="abs")


def main():
    cfg, run_dir = setup(new_run=True)
    tc, fold = cfg["training"], cfg["fold"]
    seed, device = tc["seed"] + fold, torch.device(tc["device"])
    rec = Recordings(cfg, cfg["pedal"])
    train_ds, val_ds = (ChunkDataset(rec, rec.starts(fold, s), cfg) for s in ("train", "val"))
    seed_all(seed)
    model = build_model(cfg, rec.sr).to(device)
    loss_fn = Loss(cfg).to(device)
    opt = make_optimizer(model, tc)
    sched, order = make_scheduler(opt, tc), EpochShuffle(len(train_ds), seed)
    train_data, val_data = loader(train_ds, tc, order), loader(val_ds, tc)
    warm, ramp = tc["residual_warmup_epochs"], tc["residual_ramp_epochs"]
    run_dir.mkdir(parents=True, exist_ok=True)
    tqdm.write(f"{cfg['model']} | {cfg['pedal']} fold {fold} | {n_params(model):,} parameters | "
               f"{len(train_ds):,} training items | {run_dir}")

    best, bad, history, seconds = float("inf"), 0, [], 0.0
    for epoch in tqdm(range(1, tc["epochs"] + 1), desc="epochs"):
        t0 = time.perf_counter()
        if model.residual is not None:
            model.residual.gate.fill_(min(1.0, max(0.0, (epoch - warm) / ramp)))
            if epoch == warm + 1:
                opt.param_groups[-1]["lr"] = tc["lr"] * tc["residual_lr_scale"]
                sched, bad = make_scheduler(opt, tc), 0
        order.epoch = epoch
        tr = train_epoch(model, train_data, loss_fn, opt, tc["grad_clip"], device)
        va = validate(model, val_data, loss_fn, device)
        sched.step(va["stft"])
        seconds += time.perf_counter() - t0
        history.append({"epoch": epoch, "lr": opt.param_groups[0]["lr"], "seconds": seconds,
                        **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if va["stft"] < best:
            best, bad = va["stft"], 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        tqdm.write(f"epoch {epoch:03d} | train {tr['loss']:.4f} | val {va['loss']:.4f} stft {va['stft']:.4f} "
                   f"esr {va['esr']:.4f} | lr {opt.param_groups[0]['lr']:.1e}")
        if bad >= tc["early_stopping_patience"] and epoch > tc["early_stopping_after"] and \
                not (model.residual is not None and epoch <= warm + ramp):
            tqdm.write(f"early stop: {bad} epochs without improvement of the validation STFT")
            break


if __name__ == "__main__":
    main()
