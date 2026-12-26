import argparse
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def setup(new_run):
    """Config with the command-line overrides, and the run folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--pedal")
    ap.add_argument("--model")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--device")
    now = datetime.now().strftime("%Y-%m-%d_%H-%M")
    ap.add_argument("--run", required=not new_run, default=now if new_run else None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg.update({k: getattr(args, k) for k in ("pedal", "model", "fold") if getattr(args, k) is not None})
    cfg["training"]["device"] = args.device or cfg["training"]["device"]
    return cfg, Path(cfg["output_root"]) / args.run / cfg["pedal"] / f"fold{cfg['fold']}" / cfg["model"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def db2amp(db):
    return 10.0 ** (db / 20.0)


def soft(v):
    return v / (1.0 + v.abs())


def rms(v):
    return (v.pow(2).mean() + 1e-12).sqrt()


def sig_range(raw, lo, hi):
    return lo + (hi - lo) * torch.sigmoid(raw)


def log_range(raw, lo, hi):
    return lo * (hi / lo) ** torch.sigmoid(raw)


def inv_sig_range(v, lo, hi):
    p = (v - lo) / (hi - lo)
    return math.log(p / (1.0 - p))


def inv_log_range(v, lo, hi):
    return inv_sig_range(math.log(v / lo), 0.0, math.log(hi / lo))


# filters: cascades of second-order sections, rows (b0, b1, b2, a0, a1, a2), applied by FFT

def unit_delay(hz, sr, device=None):
    w = 2.0 * math.pi * torch.as_tensor(hz, dtype=torch.float64, device=device) / sr
    return torch.polar(torch.ones_like(w), -w)


def sos_response(sos, z1):
    # float64, section by section: in float32 the denominator of a low-frequency section loses precision near DC
    b0, b1, b2, a0, a1, a2 = (c.unsqueeze(-1) for c in sos.double().unbind(-1))
    return ((b0 + b1 * z1 + b2 * z1 * z1) / (a0 + a1 * z1 + a2 * z1 * z1)).prod(-2)


def filt(x, response):
    # the tail of the impulse response wraps onto the first samples, i.e. into the pre-roll, which is not scored
    n = x.shape[-1]
    nfft = 1 << (2 * n - 1).bit_length()
    w = torch.linspace(0.0, math.pi, nfft // 2 + 1, dtype=torch.float64, device=x.device)
    H = response(torch.polar(torch.ones_like(w), -w))
    H = H.to(torch.complex64 if x.dtype == torch.float32 else torch.complex128)
    return torch.fft.irfft(torch.fft.rfft(x, nfft) * H, nfft)[..., :n]


def sos_filter(x, sos):
    return filt(x, lambda z1: sos_response(sos, z1))


def one_pole_lowpass(a):
    # y[n] = (1 - a) x[n] + a y[n-1]
    z = torch.zeros_like(a)
    return torch.stack([1 - a, z, z, torch.ones_like(a), -a, z], -1).unsqueeze(-2)


def one_pole_highpass(a):
    # 1 - one_pole_lowpass(a): exactly zero at DC
    z = torch.zeros_like(a)
    return torch.stack([a, -a, z, torch.ones_like(a), -a, z], -1).unsqueeze(-2)


def first_order(kind, fc, sr):
    k = torch.tan(math.pi * fc.double() / sr)
    b0 = k / (1 + k) if kind == "low" else 1 / (1 + k)
    z = torch.zeros_like(k)
    return torch.stack([b0, b0 if kind == "low" else -b0, z, torch.ones_like(k), (k - 1) / (k + 1), z])


def band_sos(f_hp, f_lp, sr, ref_hz):
    # first-order high-pass and low-pass, 0 dB at ref_hz
    sos = torch.stack([first_order("high", f_hp, sr), first_order("low", f_lp, sr)])
    norm = sos_response(sos, unit_delay(ref_hz, sr, sos.device)).abs()
    return torch.cat([torch.cat([sos[:1, :3] / norm, sos[:1, 3:]], -1), sos[1:]])


def dc_block_sos(hz, sr):
    r = math.exp(-2.0 * math.pi * hz / sr)
    return torch.tensor([[1.0, -1.0, 0.0, 1.0, -r, 0.0]], dtype=torch.float64)


# uniform cubic B-splines

def bspline_basis(t):
    return torch.stack([(1 - t) ** 3, 4 - 6 * t ** 2 + 3 * t ** 3, 1 + 3 * t + 3 * t ** 2 - 3 * t ** 3, t ** 3]) / 6.0


def pad_linear(table):
    # one extrapolated control point at both ends, so that the curve reaches its end points
    return torch.cat([2 * table[:1] - table[1:2], table, 2 * table[-1:] - table[-2:-1]])


def interp_rows(rows, g):
    # rows [J, K] interpolated along the gain at g [B] -> [B, K]
    if len(rows) == 1:
        return rows.expand(len(g), -1)
    s = g.clamp(0, 1) * (len(rows) - 1)
    i = s.floor().long().clamp(max=len(rows) - 2)
    w, p = bspline_basis(s - i), pad_linear(rows)
    return sum(w[k].unsqueeze(-1) * p[i + k] for k in range(4))


def eval_curve(u, cp):
    # curves cp [B, K] over [0, 1], evaluated at u [B, T]
    s = u * (cp.shape[1] - 1)
    i = s.floor().long().clamp(max=cp.shape[1] - 2)
    w, p = bspline_basis(s - i), pad_linear(cp.T).T
    return sum(w[k] * torch.gather(p, 1, i + k) for k in range(4))
