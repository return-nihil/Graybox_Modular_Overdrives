import torch
import torch.nn as nn


class MultiResolutionSTFT(nn.Module):
    """Log-magnitude L1 + 0.25 x normalised magnitude L1. components() gives per-item sums, so that any set of items
    is scored by summing them and calling pool()."""

    def __init__(self, resolutions):
        super().__init__()
        self.resolutions = [tuple(r) for r in resolutions]
        for n, _ in self.resolutions:
            self.register_buffer(f"win{n}", torch.hann_window(n), persistent=False)

    def components(self, e, t):
        out = []
        for n, hop in self.resolutions:
            em, tm = (torch.stft(v, n, hop, n, getattr(self, f"win{n}"), center=False, return_complex=True)
                      .abs().clamp_min(1e-7) for v in (e, t))
            out.append(torch.stack([(torch.log1p(10 * em) - torch.log1p(10 * tm)).abs().sum((-2, -1)),
                                    (em - tm).abs().sum((-2, -1)), tm.sum((-2, -1)),
                                    torch.full_like(tm[:, 0, 0], tm[0].numel())], -1))
        return torch.stack(out, 1)

    @staticmethod
    def pool(c):
        return (c[..., 0] / c[..., 3] + 0.25 * c[..., 1] / (c[..., 2] + 1e-5 * c[..., 3])).mean(-1)

    def forward(self, e, t):
        return self.pool(self.components(e, t).sum(0))


class StandardMRSTFT(nn.Module):
    """Test metric: spectral convergence + log-magnitude L1, auraloss default resolutions."""

    RES = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240))

    def __init__(self):
        super().__init__()
        for n, _, w in self.RES:
            self.register_buffer(f"win{n}", torch.hann_window(w), persistent=False)

    def components(self, e, t):
        out = []
        for n, hop, w in self.RES:
            em, tm = (torch.stft(v, n, hop, w, getattr(self, f"win{n}"), return_complex=True)
                      .abs().pow(2).clamp_min(1e-8).sqrt() for v in (e, t))
            out.append(torch.stack([(tm - em).pow(2).sum((-2, -1)), tm.pow(2).sum((-2, -1)),
                                    (tm.log() - em.log()).abs().sum((-2, -1)),
                                    torch.full_like(tm[:, 0, 0], tm[0].numel())], -1))
        return torch.stack(out, 1)

    @staticmethod
    def pool(c):
        return (c[..., 0].sqrt() / c[..., 1].sqrt() + c[..., 2] / c[..., 3]).mean(-1)


def esr(e, t):
    return (e - t).pow(2).sum() / (t.pow(2).sum() + 1e-8)


class Loss(nn.Module):
    AUDIO = ("time", "stft", "esr", "dc")

    def __init__(self, cfg):
        super().__init__()
        self.w = {k: float(v) for k, v in {**cfg["loss"]["weights"], **cfg["regularizers"]}.items()}
        self.stft = MultiResolutionSTFT(cfg["loss"]["stft_resolutions"])

    def forward(self, estimate, target, reg):
        e = estimate[..., -target.shape[-1]:]
        level = target.abs().mean() + 1e-4
        m = {"time": (e - target).abs().mean() / level, "stft": self.stft(e, target), "esr": esr(e, target),
             "dc": (e.mean(-1) - target.mean(-1)).abs().mean() / level}
        total = sum(self.w[k] * m[k] for k in self.AUDIO) + sum(self.w[k] * v for k, v in reg.items())
        return total, {"loss": total, **m}
