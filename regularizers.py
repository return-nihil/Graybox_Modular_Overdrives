import torch

from utils import rms


def second_differences(rows):
    def d2(r):
        return (r[:, 2:] - 2 * r[:, 1:-1] + r[:, :-2]).pow(2).mean() if r.shape[1] > 2 else r.new_zeros(())
    return d2(rows), d2(rows.T)


def clipper(rows_pos, rows_neg):
    (xp, gp), (xn, gn) = second_differences(rows_pos), second_differences(rows_neg)
    return {"spline_smooth_x": 0.5 * (xp + xn), "spline_smooth_gain": 0.5 * (gp + gn)}


def eq(gain_db, octaves):
    return (rms(gain_db) + 6.0 * rms(octaves)).float()


def dynamic_bias(depth):
    return depth.abs()


def memory(correction):
    return rms(correction)


def shaper(rows, out, v, f_hp, f_lp, hp_min, lp_max):
    return {"shaper_smooth_x": second_differences(rows)[0],
            "shaper_activity": (out - v).pow(2).mean() / (v.detach().pow(2).mean() + 1e-8),
            "shaper_flatness": torch.log2(f_hp / hp_min) + torch.log2(lp_max / f_lp)}


def output_level(out_db):
    return out_db.abs().mean()


def residual(correction, y):
    return correction.pow(2).mean() / (y.detach().pow(2).mean() + 1e-8)
