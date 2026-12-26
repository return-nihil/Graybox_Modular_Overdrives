import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import regularizers
from utils import (band_sos, db2amp, eval_curve, interp_rows, inv_log_range, inv_sig_range, log_range,
                   one_pole_highpass, one_pole_lowpass, sig_range, soft, sos_filter, sos_response, unit_delay)


class GainCurve(nn.Module):
    """Drive added by the gain knob: E g^kappa."""

    def __init__(self, c):
        super().__init__()
        self.extra_max, self.gamma_range = c["gain_extra_max_db"], c["gain_gamma_range"]
        self.raw_extra = nn.Parameter(torch.tensor(inv_sig_range(24.0, 0.0, self.extra_max)))
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))

    def forward(self, g):
        kappa = sig_range(self.raw_gamma, *self.gamma_range)
        return self.extra_max * torch.sigmoid(self.raw_extra) * g.clamp_min(1e-6) ** kappa


class KnobEQ(nn.Module):
    """Low shelf, two peaks, high shelf (RBJ) whose gains and centre frequencies follow one knob. 0 dB at
    reference_hz for every knob value (pre-clip EQ) or only at ref_knob (tone stack)."""
    KINDS = ("low", "peak", "peak", "high")
    RANGES = ((45.0, 500.0), (120.0, 1800.0), (700.0, 6500.0), (2500.0, 16000.0))
    INIT_HZ = (160.0, 520.0, 2300.0, 6500.0)

    def __init__(self, sr, c, reference_hz, ref_knob=None):
        super().__init__()
        self.sr, self.ref_hz, self.ref_knob = sr, reference_hz, ref_knob
        self.max_db, self.delta_db, self.delta_oct = c["max_db"], c["delta_db"], c["delta_oct"]
        ranges = torch.tensor([(lo, min(hi, 0.46 * sr)) for lo, hi in self.RANGES], dtype=torch.float64)
        self.register_buffer("f_lo", ranges[:, 0], persistent=False)
        self.register_buffer("f_hi", ranges[:, 1], persistent=False)
        q0 = inv_sig_range(0.75, 0.3, 3.0)
        self.raw_f = nn.Parameter(torch.tensor([inv_log_range(f, lo, hi)
                                                for f, (lo, hi) in zip(self.INIT_HZ, ranges.tolist())]))
        self.raw_q = nn.Parameter(torch.tensor([q0, q0]))
        self.raw_g = nn.Parameter(torch.zeros(4))
        self.raw_dg = nn.Parameter(torch.zeros(2, 4))
        self.raw_df = nn.Parameter(torch.zeros(2, 4))

    def params(self, knob):
        u = (2.0 * knob.double() - 1.0).unsqueeze(-1)
        basis = torch.stack([u, u * u - 1.0 / 3.0])
        shrink = torch.tensor([1.0, 0.55], dtype=torch.float64, device=u.device).view(2, 1, 1)
        gain = (self.max_db * torch.tanh(self.raw_g.double())
                + (basis * self.delta_db * shrink * torch.tanh(self.raw_dg.double())[:, None]).sum(0))
        octs = (basis * self.delta_oct * shrink * torch.tanh(self.raw_df.double())[:, None]).sum(0)
        f0 = self.f_lo * (self.f_hi / self.f_lo) ** torch.sigmoid(self.raw_f.double())
        freq = torch.clamp(f0 * 2.0 ** octs, self.f_lo, self.f_hi)
        q_peak = 0.3 + 2.7 * torch.sigmoid(self.raw_q.double())
        shelf = q_peak.new_full((1,), math.sqrt(0.5))
        return freq, torch.cat([shelf, q_peak, shelf]).expand_as(freq), gain, octs

    def _sos(self, knob):
        freq, q, gain, _ = self.params(knob)
        w0 = 2.0 * math.pi * freq / self.sr
        c, s, A = torch.cos(w0), torch.sin(w0), 10.0 ** (gain / 40.0)
        rows = []
        for i, kind in enumerate(self.KINDS):
            ci, si, a = c[:, i], s[:, i], A[:, i]
            if kind == "peak":
                al = si / (2.0 * q[:, i])
                rows.append(torch.stack([1 + al * a, -2 * ci, 1 - al * a, 1 + al / a, -2 * ci, 1 - al / a], -1))
            else:
                g = 1.0 if kind == "low" else -1.0
                beta = 2.0 * a.sqrt() * si / math.sqrt(2.0)
                rows.append(torch.stack([a * ((a + 1) - g * (a - 1) * ci + beta),
                                         g * 2 * a * ((a - 1) - g * (a + 1) * ci),
                                         a * ((a + 1) - g * (a - 1) * ci - beta),
                                         (a + 1) + g * (a - 1) * ci + beta,
                                         -g * 2 * ((a - 1) + g * (a + 1) * ci),
                                         (a + 1) + g * (a - 1) * ci - beta], -1))
        sos = torch.stack(rows, -2)
        return sos / sos[..., 3:4]

    def sos(self, knob):
        # the gain at reference_hz is folded into the first section
        sos = self._sos(knob)
        ref = sos if self.ref_knob is None else self._sos(knob.new_full((1,), self.ref_knob))
        norm = sos_response(ref, unit_delay([self.ref_hz], self.sr, knob.device)).abs()
        first = torch.zeros(4, 6, dtype=torch.float64, device=knob.device)
        first[0, :3] = 1.0
        return sos * (1.0 + first * (1.0 / norm.unsqueeze(-1) - 1.0))

    def forward(self, x, knob):
        _, _, gain, octs = self.params(knob)
        return sos_filter(x, self.sos(knob)), regularizers.eq(gain, octs)


class Bias(nn.Module):
    """u' = u + b,   e[n] = a e[n-1] + (1 - a) soft(|u'[n]|),   z = u' + delta e[n]"""

    def __init__(self, sr, c):
        super().__init__()
        self.sr, self.static_max, self.dynamic_max, self.tau_range = sr, c["static_max"], c["dynamic_max"], c["tau_ms"]
        self.raw_static = nn.Parameter(torch.tensor(0.0))
        self.raw_depth = nn.Parameter(torch.tensor(0.0))
        self.raw_tau = nn.Parameter(torch.tensor(0.0))

    def params(self):
        return (self.static_max * torch.tanh(self.raw_static), self.dynamic_max * torch.tanh(self.raw_depth),
                torch.exp(-1000.0 / (self.sr * log_range(self.raw_tau.double(), *self.tau_range))))

    def forward(self, u):
        b, depth, a = self.params()
        u = u + b
        return u + depth * sos_filter(soft(u.abs()), one_pole_lowpass(a)), regularizers.dynamic_bias(depth)


class Clipper(nn.Module):
    """Monotone cubic B-spline surface f(z, g) on u = tanh(|z| / scale), one branch per sign. f'(0) = 1 and the two
    ceilings have geometric mean 1 in every gain row: the drive sets the gain, the output stage the level."""

    def __init__(self, c):
        super().__init__()
        self.kx, self.kg = c["points"], c["gain_points"]
        self.scale_range, self.asym_max, self.floor = c["scale_range"], c["asymmetry_max_log"], c["increment_floor"]
        ramp = torch.linspace(0.0, 1.0, self.kx - 2)
        knee = 0.15 + 0.35 * torch.linspace(0.0, 1.0, self.kg)[:, None]
        self.raw_pos = nn.Parameter(-0.15 - knee * ramp)
        self.raw_neg = nn.Parameter(-0.15 - knee * ramp)
        self.raw_asym = nn.Parameter(torch.zeros(self.kg))
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

    def _rows(self, raw, ceil, scale):
        # monotone rows [kg, kx] from 0 to ceil; d0 solves f'(0) = 1
        d = F.softplus(raw) + self.floor
        d0 = scale * d.sum(-1, keepdim=True) / (ceil[:, None] * (self.kx - 1) - scale)
        cum = F.pad(torch.cumsum(torch.cat([d0, d], -1), -1), (1, 0))
        return ceil[:, None] * cum / cum[:, -1:]

    def surface(self, g):
        scale = sig_range(self.raw_scale, *self.scale_range)
        half = 0.5 * self.asym_max * torch.tanh(self.raw_asym)
        rows_p, rows_n = self._rows(self.raw_pos, half.exp(), scale), self._rows(self.raw_neg, (-half).exp(), scale)
        return {"scale": scale, "rows_p": rows_p, "rows_n": rows_n,
                "cp": interp_rows(rows_p, g), "cn": interp_rows(rows_n, g)}

    def apply(self, z, surf):
        u = torch.tanh(z.abs() / surf["scale"])
        return torch.where(z >= 0, eval_curve(u, surf["cp"]), -eval_curve(u, surf["cn"]))

    def forward(self, z, g):
        surf = self.surface(g)
        return self.apply(z, surf), regularizers.clipper(surf["rows_p"], surf["rows_n"])


class Memory(nn.Module):
    """Zero-DC exponential kernels on the rectified, compressed clipped excess f(z) - z."""

    def __init__(self, sr, c):
        super().__init__()
        self.sr, self.tau_ranges, self.depth_max = sr, c["tau_ms"], c["depth_max"]
        k = len(self.tau_ranges)
        init = torch.linspace(0.18, -0.12, k)
        self.raw_tau = nn.Parameter(torch.zeros(k))
        self.raw_pos = nn.Parameter(init.clone())
        self.raw_neg = nn.Parameter(init.flip(0))
        self.raw_depth = nn.Parameter(torch.tensor(-1.6))

    def params(self):
        tau = torch.stack([log_range(r, lo, hi) for r, (lo, hi) in zip(self.raw_tau.double(), self.tau_ranges)])
        wp, wn = torch.tanh(self.raw_pos), torch.tanh(self.raw_neg)
        return torch.exp(-1000.0 / (self.sr * tau)), wp / (wp.abs().sum() + 1e-6), wn / (wn.abs().sum() + 1e-6), \
            self.depth_max * torch.sigmoid(self.raw_depth)

    def forward(self, z, y):
        a, wp, wn, depth = self.params()
        excess = soft(y - z)
        rect = torch.stack([F.relu(excess), F.relu(-excess)], 1).unsqueeze(2)
        hp = sos_filter(rect, one_pole_highpass(a))
        corr = depth * (torch.einsum("bkt,k->bt", hp[:, 0], wp) - torch.einsum("bkt,k->bt", hp[:, 1], wn))
        return y + corr, regularizers.memory(corr)


class SecondStage(nn.Module):
    """Interstage filter (first-order high-pass and low-pass) followed by a free static curve phi: cubic B-spline over
    [-range, range], linear outside, with phi(0) = 0 and the RMS of the identity."""
    GRID = 129

    def __init__(self, sr, c, reference_hz):
        super().__init__()
        self.sr, self.ref_hz, self.range = sr, reference_hz, c["range"]
        self.hp_range = tuple(c["hp_hz"])
        self.lp_range = (c["lp_hz"][0], min(c["lp_hz"][1], 0.45 * sr))
        self.raw_hp = nn.Parameter(torch.tensor(-4.0))
        self.raw_lp = nn.Parameter(torch.tensor(4.0))
        self.cp = nn.Parameter(torch.linspace(-self.range, self.range, c["points"])[None])
        self.register_buffer("u_grid", torch.linspace(0.0, 1.0, self.GRID), persistent=False)
        self.register_buffer("u_zero", torch.tensor([0.5]), persistent=False)
        self.identity_rms = torch.linspace(-self.range, self.range, self.GRID).pow(2).mean().sqrt().item()

    def cutoffs(self):
        return log_range(self.raw_hp, *self.hp_range), log_range(self.raw_lp, *self.lp_range)

    def sos(self):
        return band_sos(*self.cutoffs(), self.sr, self.ref_hz)

    def rows(self):
        p = self.cp - eval_curve(self.u_zero.expand(1, 1), self.cp)
        vals = eval_curve(self.u_grid.expand(1, -1), p)
        return p * (self.identity_rms / (vals.pow(2).mean(-1, keepdim=True) + 1e-12).sqrt())

    def apply(self, v, cp):
        a, k = self.range, cp.shape[1]
        y = eval_curve((v.clamp(-a, a) + a) / (2 * a), cp)
        slope_hi = ((cp[:, -1] - cp[:, -2]) * (k - 1) / (2 * a)).unsqueeze(-1)
        slope_lo = ((cp[:, 1] - cp[:, 0]) * (k - 1) / (2 * a)).unsqueeze(-1)
        return y + slope_hi * F.relu(v - a) - slope_lo * F.relu(-a - v)

    def forward(self, y):
        v = sos_filter(y, self.sos())
        rows = self.rows()
        out = self.apply(v, rows.expand(len(y), -1))
        return out, regularizers.shaper(rows, out, v, *self.cutoffs(), self.hp_range[0], self.lp_range[1])


class CleanPath(nn.Module):
    """Dry input x level(g), first-order high-pass and low-pass."""

    def __init__(self, sr, c, reference_hz):
        super().__init__()
        self.sr, self.ref_hz = sr, reference_hz
        self.level_range, self.delta = c["level_db"], c["level_delta_db"]
        self.hp_range, self.lp_range = c["hp_hz"], (c["lp_hz"][0], min(c["lp_hz"][1], 0.45 * sr))
        self.raw_level = nn.Parameter(torch.tensor(inv_sig_range(c["init_db"], *self.level_range)))
        self.raw_slope = nn.Parameter(torch.tensor(0.0))
        self.raw_hp = nn.Parameter(torch.tensor(inv_log_range(40.0, *self.hp_range)))
        self.raw_lp = nn.Parameter(torch.tensor(inv_log_range(8000.0, *self.lp_range)))

    def params(self, g):
        f_hp, f_lp = log_range(self.raw_hp, *self.hp_range), log_range(self.raw_lp, *self.lp_range)
        sos = band_sos(f_hp, f_lp, self.sr, self.ref_hz)
        return sos, sig_range(self.raw_level, *self.level_range) + self.delta * torch.tanh(self.raw_slope) * (g - 0.5)

    def forward(self, x, g):
        sos, level = self.params(g)
        return sos_filter(x, sos) * db2amp(level).unsqueeze(-1)


class ResidualTCN(nn.Module):
    """Causal TCN with FiLM conditioning on the knobs. The output starts at zero, is soft-bounded to +-max_amplitude
    and scaled by `gate` (warm-up)."""

    def __init__(self, c):
        super().__init__()
        ch, self.k, self.dil, self.max_amp = c["channels"], c["kernel"], tuple(c["dilations"]), c["max_amplitude"]
        self.ch = ch
        self.inp = nn.Conv1d(3, ch, 1)
        self.convs = nn.ModuleList(nn.Conv1d(ch, ch, self.k, dilation=d) for d in self.dil)
        self.mix = nn.ModuleList(nn.Conv1d(ch, ch, 1) for _ in self.dil)
        self.film = nn.Linear(4, 2 * ch * len(self.dil))
        self.out = nn.Conv1d(ch, 1, 1)
        for m in (self.film, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.register_buffer("gate", torch.tensor(1.0))

    def forward(self, feats, g, t):
        film = self.film(torch.stack([g, g * g, t, t * t], -1)).view(len(g), len(self.dil), 2, self.ch, 1)
        h = self.inp(feats)
        for i, (conv, mix) in enumerate(zip(self.convs, self.mix)):
            hp = F.pad(h, ((self.k - 1) * self.dil[i], 0))
            h = h + mix(torch.tanh(conv(hp) * (1 + film[:, i, 0]) + film[:, i, 1]))
        return self.max_amp * torch.tanh(self.out(h)[:, 0] / self.max_amp) * self.gate


class KnobCurve(nn.Module):
    """Zero-mean knob dependence a u + b (u^2 - 1/3), u = 2k - 1."""

    def __init__(self, max_delta):
        super().__init__()
        self.max_delta = max_delta
        self.raw = nn.Parameter(torch.zeros(2))

    def forward(self, k):
        u = 2.0 * k - 1.0
        a, b = self.max_delta * torch.tanh(self.raw)
        return a * u + b * (u * u - 1.0 / 3.0)
