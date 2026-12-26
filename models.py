import torch
import torch.nn as nn

import regularizers
from modules import Bias, CleanPath, Clipper, GainCurve, KnobCurve, KnobEQ, Memory, ResidualTCN, SecondStage
from utils import db2amp, dc_block_sos, inv_sig_range, sig_range, soft, sos_filter


class Graybox(nn.Module):
    """Core plus the optional modules (in brackets):

    x ─ drive d(g) ─ [pre] ─ [bias] ─ clipper ─ [memory] ─ [shaper] ─(+)─(+)─ tone ─ dc block ─ output ─ [level] ─ y
    │                            │                                    │   │
    └──────────── [clean] ───────┼────────────────────────────────────┘   │
                                 └─────────────── [residual] ─────────────┘
    """

    def __init__(self, sr, c, modules):
        super().__init__()
        on = set(modules)
        self.sr, self.ref_hz = sr, c["reference_hz"]
        self.drive_range, self.out_max = c["drive_db_range"], c["output_db_max"]
        self.register_buffer("dc_sos", dc_block_sos(c["dc_block_hz"], sr), persistent=False)

        self.raw_drive = nn.Parameter(torch.tensor(inv_sig_range(0.0, *self.drive_range)))
        self.gain = GainCurve(c)
        self.pre = KnobEQ(sr, c["pre_eq"], self.ref_hz) if "pre" in on else None
        self.bias = Bias(sr, c["bias"]) if "bias" in on else None
        self.clipper = Clipper(c["clipper"])
        self.memory = Memory(sr, c["memory"]) if "memory" in on else None
        self.shaper = SecondStage(sr, c["shaper"], self.ref_hz) if "shaper" in on else None
        self.clean = CleanPath(sr, c["clean"], self.ref_hz) if "clean" in on else None
        self.residual = ResidualTCN(c["residual"]) if "residual" in on else None
        self.tone = KnobEQ(sr, c["tone_eq"], self.ref_hz, ref_knob=0.5)
        self.raw_out = nn.Parameter(torch.tensor(0.0))
        self.level = KnobCurve(c["level_delta_db"]) if "level" in on else None

    def drive_db(self, g):
        """d(g) = d0 + E g^kappa."""
        return sig_range(self.raw_drive, *self.drive_range) + self.gain(g)

    def output_db(self, g):
        db = self.out_max * torch.tanh(self.raw_out)
        return db + self.level(g) if self.level is not None else db.expand_as(g)

    def forward(self, x, gain, tone):
        """x [B, T], gain [B], tone [B] in [0, 1] -> y [B, T], {regularizer: value}"""
        reg = {}
        z = x * db2amp(self.drive_db(gain)).unsqueeze(-1)
        if self.pre is not None:
            z, reg["pre_filter"] = self.pre(z, gain)
        if self.bias is not None:
            z, reg["dynamic_bias"] = self.bias(z)
        y, clipper_reg = self.clipper(z, gain)
        reg.update(clipper_reg)
        if self.memory is not None:
            y, reg["memory"] = self.memory(z, y)
        if self.shaper is not None:
            y, shaper_reg = self.shaper(y)
            reg.update(shaper_reg)
        if self.clean is not None:
            y = y + self.clean(x, gain)
        if self.residual is not None:
            corr = self.residual(torch.stack([soft(z), y, x], 1), gain, tone)
            reg["residual"] = regularizers.residual(corr, y)
            y = y + corr
        y, reg["tone_filter"] = self.tone(y, tone)
        out_db = self.output_db(gain)
        reg["output_level"] = regularizers.output_level(out_db)
        y = sos_filter(y, self.dc_sos)
        return y * db2amp(out_db).unsqueeze(-1), reg


def build_model(cfg, sr):
    return Graybox(sr, cfg["graybox"], cfg["models"][cfg["model"]])
