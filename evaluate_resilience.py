"""
evaluate_resilience.py - experiments for the tiled (v2) scheme.

  1. Overhead / speed / loss-resilience vs tile size T
  2. Tamper localisation (bit flips, record swap, record replacement)
  3. Random bit errors on the channel: tiled (with / without chaos) vs monolithic AES-GCM vs
     Poetro-style block-wise EtM-HMAC (fail-closed) vs UNauthenticated chaos, with the analytic curve
  4. Burst packet loss: chaotic tile interleaving on/off (largest lost region, PSNR after fill),
     per-image means, mean +- std and a paired t-test
  5. Hash-exposure check against the closest prior design

Usage:
  python evaluate_resilience.py --data path/to/xray_folder --n 30 --size 256 --reps 3 --out results_resilience
  python evaluate_resilience.py          # synthetic images: code check only, NOT for the paper
"""
import argparse
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage, stats

import baselines as bl
import chaos_aes as ca
import evaluate as ev

MASTER = ev.MASTER
BLUE, ORANGE, AQUA = ev.BLUE, ev.ORANGE, ev.AQUA
INK, MUTED, GRID = ev.INK, ev.MUTED, ev.GRID
TILE_SIZES = (16, 32, 64, 128)
BERS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
LOSS_RATES = (0.05, 0.10, 0.20, 0.30)
T_MAIN = 32
B_POETRO = 16


def ms(vals, f=".1f"):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():{f}} ± {v.std(ddof=1) if len(v) > 1 else 0.0:{f}}"


def wilson(vals, z=1.96):
    """Proportion (%) of all-or-nothing outcomes (values 0 or 100) with a 95% Wilson interval."""
    v = np.asarray(vals, dtype=float)
    n = len(v); k = float((v >= 50).sum()); p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{100 * p:.1f} [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}] ({int(k)}/{n})"


def analytic_recovered(ber, shape, T, itemsize=1, tag=ca.TAG_LEN):
    """Expected % of pixels in tiles with zero bit errors: sum_t area_t * (1-ber)^(8*(bytes_t+tag))."""
    grid = ca._tile_grid(shape, T)
    tot = float(shape[0] * shape[1])
    return 100.0 * sum(((r1 - r0) * (c1 - c0) / tot) * (1 - ber) ** (8 * ((r1 - r0) * (c1 - c0) * itemsize + tag))
                       for r0, r1, c0, c1 in grid)


# scheme adapters: encrypt -> package, layout -> [(offset, size, tile_index)], decrypt -> ok mask
SCHEMES = {
    "Proposed (tiled chaos+GCM, T=32)": dict(
        enc=lambda a, n: ca.encrypt_tiled(a, MASTER, tile=T_MAIN, nonce=n),
        lay=lambda p: ca.tiled_layout(p, MASTER), dec=lambda p: ca.decrypt_tiled(p, MASTER)[:2], T=T_MAIN),
    "Tiled AES-GCM, no chaos (T=32)": dict(
        enc=lambda a, n: ca.encrypt_tiled(a, MASTER, tile=T_MAIN, nonce=n, chaos=False),
        lay=lambda p: ca.tiled_layout(p, MASTER), dec=lambda p: ca.decrypt_tiled(p, MASTER)[:2], T=T_MAIN),
    "Poetro-style EtM-HMAC (B=16)": dict(
        enc=lambda a, n: bl.poetro_encrypt(a, MASTER, n, B=B_POETRO),
        lay=bl.poetro_layout, dec=lambda p: bl.poetro_decrypt(p, MASTER)[:2], T=B_POETRO),
}


def px_fraction(mask, grid, shape):
    """fraction of pixels covered by tiles where mask is True"""
    px = sum((r1 - r0) * (c1 - c0) for (r0, r1, c0, c1), m in zip(grid, mask) if m)
    return px / float(shape[0] * shape[1])


def flip_bits(buf, positions_bits):
    b = bytearray(buf)
    for p in positions_bits:
        b[p // 8] ^= 1 << (p % 8)
    return bytes(b)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def fill_nearest(img, valid):
    if valid.all():
        return img
    if not valid.any():
        return np.zeros_like(img)
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return img[tuple(idx)]


def fill_biharmonic(img, valid):
    """Standard inpainting of the lost tiles (skimage biharmonic); lost pixels are only estimated, never trusted."""
    if valid.all():
        return img
    from skimage.restoration import inpaint_biharmonic
    out = inpaint_biharmonic(img.astype(np.float64) / 255.0, ~valid)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def pixel_mask(ok, grid, shape):
    m = np.zeros(shape, dtype=bool)
    for (r0, r1, c0, c1), good in zip(grid, ok):
        if good:
            m[r0:r1, c0:c1] = True
    return m


# ------------------------------------------------------------------------------ experiments
def exp_tile_size(images, rng):
    rows = []
    for T in TILE_SIZES:
        ov, te, td, rec = [], [], [], []
        for name, arr in images:
            raw = arr.size * arr.dtype.itemsize
            t = time.perf_counter(); pkg = ca.encrypt_tiled(arr, MASTER, tile=T, nonce=rng.bytes(16)); te.append(time.perf_counter() - t)
            t = time.perf_counter(); out, ok, _ = ca.decrypt_tiled(pkg, MASTER); td.append(time.perf_counter() - t)
            assert ok.all() and np.array_equal(out, arr)
            ov.append(100.0 * (len(pkg) - raw) / raw)
            lay = ca.tiled_layout(pkg, MASTER)
            body0 = lay[0][0]
            nbits = (len(pkg) - body0) * 8
            nflip = rng.binomial(nbits, 1e-4)
            pos = rng.choice(nbits, size=nflip, replace=False) + body0 * 8 if nflip else []
            out, ok, _ = ca.decrypt_tiled(flip_bits(pkg, pos), MASTER)
            grid = ca._tile_grid(arr.shape, T)
            rec.append(100.0 * px_fraction(ok, grid, arr.shape))
        rows.append({"T": T, "tiles": len(ca._tile_grid(images[0][1].shape, T)),
                     "overhead_%": np.mean(ov), "enc_ms": 1000 * np.mean(te), "dec_ms": 1000 * np.mean(td),
                     "recovered_%_at_BER_1e-4": np.mean(rec)})
    return rows


def exp_tamper(images, rng):
    rows = []
    for sname, sc in SCHEMES.items():
      for attack in ("bit flip", "record swap", "record replaced (random bytes)"):
        for frac in (0.01, 0.05, 0.20):
            tp = fp = fn = silent = tamp_total = 0
            for name, arr in images:
                pkg = sc["enc"](arr, rng.bytes(16))
                lay = sc["lay"](pkg)
                n = len(lay)
                k = max(1, int(round(frac * n)))
                b = bytearray(pkg)
                truth = set()
                if attack == "record swap":
                    cand = [i for i in range(n) if lay[i][1] == lay[0][1]]
                    pairs = rng.permutation(cand)[: 2 * max(1, k // 2)]
                    for a_, b_ in zip(pairs[::2], pairs[1::2]):
                        (oa, sa, ta), (ob, sb, tb) = lay[a_], lay[b_]
                        ra, rb = bytes(b[oa:oa + sa]), bytes(b[ob:ob + sb])
                        b[oa:oa + sa], b[ob:ob + sb] = rb, ra
                        truth |= {ta, tb}
                else:
                    for p in rng.choice(n, size=k, replace=False):
                        o, s_, t_idx = lay[p]
                        if attack == "bit flip":
                            bit = int(rng.integers(0, s_ * 8))
                            b[o + bit // 8] ^= 1 << (bit % 8)
                        else:
                            b[o:o + s_] = rng.bytes(s_)
                        truth.add(t_idx)
                _, ok = sc["dec"](bytes(b))
                flagged = set(np.where(~ok)[0].tolist())
                tp += len(flagged & truth); fp += len(flagged - truth); fn += len(truth - flagged)
                silent += len([t for t in truth if ok[t]])
                tamp_total += len(truth)
            prec = tp / (tp + fp) if tp + fp else 1.0
            rec = tp / (tp + fn) if tp + fn else 1.0
            rows.append({"scheme": sname, "attack": attack, "tampered_tiles_%": 100 * frac, "tampered_total": tamp_total,
                         "precision": prec, "recall": rec, "silently_accepted": silent, "false_alarms": fp})
    return rows


def exp_bit_errors(images, rng, T=T_MAIN, reps=3):
    """One package per (image, rep) and scheme; every BER is applied to the same package.
    Samples = images x reps; tables report mean ± std over samples."""
    samples = {ber: {k: [] for k in ("tiled", "nochaos", "tiled16", "mono", "poetro_img", "poetro_blocks", "unauth")} for ber in BERS}
    for name, arr in images:
        grid = ca._tile_grid(arr.shape, T)
        data = ca._to_bytes(np.ascontiguousarray(arr))
        for rep in range(reps):
            tiled = SCHEMES["Proposed (tiled chaos+GCM, T=32)"]; noch = SCHEMES["Tiled AES-GCM, no chaos (T=32)"]
            pk_t = tiled["enc"](arr, rng.bytes(16)); pk_n = noch["enc"](arr, rng.bytes(16))
            pk_p = SCHEMES["Poetro-style EtM-HMAC (B=16)"]["enc"](arr, rng.bytes(16))
            t16 = dict(lay=lambda p: ca.tiled_layout(p, MASTER), dec=lambda p: ca.decrypt_tiled(p, MASTER)[:2])
            pk_16 = ca.encrypt_tiled(arr, MASTER, tile=16, nonce=rng.bytes(16))     # same granularity as the Poetro-style B=16
            grid16 = ca._tile_grid(arr.shape, 16); b016 = ca.tiled_layout(pk_16, MASTER)[0][0]
            mono = ca.encrypt(arr, MASTER, nonce=rng.bytes(16))
            mb0 = 4 + int.from_bytes(mono[:4], "big") + 48
            H = ca.image_hash(arr)
            _, seeds, _ = ca.derive_session(MASTER, bytes(16), H)
            scr = ca.chaos_forward(data, seeds)
            b0t, b0n, b0p = (ca.tiled_layout(pk_t, MASTER)[0][0], ca.tiled_layout(pk_n, MASTER)[0][0], bl.poetro_layout(pk_p)[0][0])
            for ber in BERS:
                S = samples[ber]
                # tiled (with chaos) and tiled (no chaos): same channel statistics, independent draws
                for key, pk, b0, sc, gd in (("tiled", pk_t, b0t, tiled, grid), ("nochaos", pk_n, b0n, noch, grid), ("tiled16", pk_16, b016, t16, grid16)):
                    nbits = (len(pk) - b0) * 8
                    nflip = rng.binomial(nbits, ber)
                    pos = (rng.choice(nbits, size=nflip, replace=False) + b0 * 8) if nflip else []
                    out, ok = sc["dec"](flip_bits(pk, pos))
                    for (r0, r1, c0, c1), good in zip(gd, ok):          # recovered tiles must be exact
                        if good:
                            assert np.array_equal(out[r0:r1, c0:c1], arr[r0:r1, c0:c1])
                    S[key].append(100.0 * px_fraction(ok, gd, arr.shape))
                # monolithic AES-GCM (all-or-nothing)
                nb = (len(mono) - mb0) * 8
                nf = rng.binomial(nb, ber)
                if nf == 0:
                    S["mono"].append(100.0)
                else:
                    try:
                        ca.decrypt(flip_bits(mono, rng.choice(nb, size=nf, replace=False) + mb0 * 8), MASTER); S["mono"].append(100.0)
                    except ca.AuthenticationError:
                        S["mono"].append(0.0)
                # Poetro-style: per-block tags (localisation) but fail-closed release policy
                nbp = (len(pk_p) - b0p) * 8
                nfp = rng.binomial(nbp, ber)
                posp = (rng.choice(nbp, size=nfp, replace=False) + b0p * 8) if nfp else []
                _, okp = SCHEMES["Poetro-style EtM-HMAC (B=16)"]["dec"](flip_bits(pk_p, posp))
                S["poetro_img"].append(100.0 if okp.all() else 0.0)
                S["poetro_blocks"].append(100.0 * float(okp.mean()))
                # unauthenticated chaos-only stage: corrupted pixels are accepted silently
                nb2 = len(scr) * 8
                nf2 = rng.binomial(nb2, ber)
                bad = scr.copy()
                if nf2:
                    for p in rng.choice(nb2, size=nf2, replace=False):
                        bad[p // 8] ^= 1 << (p % 8)
                S["unauth"].append(100.0 * float((ca.chaos_inverse(bad, seeds) != data).mean()))
    shape = images[0][1].shape
    rows = []
    for ber in BERS:
        S = samples[ber]
        rows.append({"BER": ber,
                     "analytic_tiled_%": analytic_recovered(ber, shape, T), "analytic_T16_%": analytic_recovered(ber, shape, 16),
                     "tiled_chaos+GCM_%": S["tiled"], "tiled_GCM_no_chaos_%": S["nochaos"], "tiled_chaos+GCM_T16_%": S["tiled16"],
                     "monolithic_GCM_%": S["mono"], "analytic_mono_%": 100.0 * (1 - ber) ** (8 * (shape[0] * shape[1] + 16)),
                     "poetro_style_released_%": S["poetro_img"], "poetro_style_blocks_verified_%": S["poetro_blocks"],
                     "unauth_chaos_silently_wrong_%": S["unauth"]})
    return rows


def exp_burst(images, rng, T=T_MAIN, trials=5):
    per = {}                                     # (shuffle, rate) -> dict of per-image mean lists
    for shuffle in (False, True):
        for rate in LOSS_RATES:
            d = {"largest": [], "rec": [], "ps": [], "pb": []}
            for name, arr in images:
                pkg = ca.encrypt_tiled(arr, MASTER, tile=T, shuffle=shuffle, nonce=rng.bytes(16))
                lay = ca.tiled_layout(pkg, MASTER)
                n = len(lay)
                k = max(1, int(round(rate * n)))
                grid = ca._tile_grid(arr.shape, T)
                gr, gc = math.ceil(arr.shape[0] / T), math.ceil(arr.shape[1] / T)
                lg, fr, ps, pb = [], [], [], []
                for _ in range(trials):
                    start = int(rng.integers(0, n - k + 1))
                    b = bytearray(pkg)
                    for o, s_, _t in lay[start:start + k]:
                        b[o:o + s_] = bytes(s_)                      # erased records
                    out, ok, _ = ca.decrypt_tiled(bytes(b), MASTER)
                    lost = (~ok).reshape(gr, gc)
                    lab, cnt = ndimage.label(lost)
                    lg.append(int(np.bincount(lab.ravel())[1:].max()) if cnt else 0)
                    fr.append(100.0 * px_fraction(ok, grid, arr.shape))
                    pm = pixel_mask(ok, grid, arr.shape)
                    ps.append(psnr(arr, fill_nearest(out, pm)))
                    pb.append(psnr(arr, fill_biharmonic(out, pm)))
                d["largest"].append(np.mean(lg)); d["rec"].append(np.mean(fr))
                d["ps"].append(np.mean([p for p in ps if np.isfinite(p)] or [np.nan]))
                d["pb"].append(np.mean([p for p in pb if np.isfinite(p)] or [np.nan]))
            per[(shuffle, rate)] = d
    rows, tests = [], []
    for shuffle in (False, True):
        for rate in LOSS_RATES:
            d = per[(shuffle, rate)]
            rows.append({"interleaving": "chaotic order" if shuffle else "sequential order", "burst_loss_%": 100 * rate,
                         "recovered_exact_%": ms(d["rec"]), "largest_lost_region_tiles": ms(d["largest"], ".2f"),
                         "PSNR_nearest_fill_dB": ms(d["ps"], ".2f"), "PSNR_biharmonic_dB": ms(d["pb"], ".2f")})
    for rate in LOSS_RATES:
        a, b = per[(True, rate)], per[(False, rate)]
        row = {"burst_loss_%": 100 * rate}
        for key, label in (("largest", "largest_region"), ("ps", "PSNR_nearest"), ("pb", "PSNR_biharmonic")):
            diff = np.asarray(a[key]) - np.asarray(b[key])
            p = stats.ttest_rel(a[key], b[key]).pvalue if len(diff) > 1 else float("nan")
            row[f"{label}: chaotic - sequential (paired mean ± std)"] = ms(diff, ".2f")
            row[f"{label} p"] = f"{p:.3g}"
        tests.append(row)
    return rows, tests


def exp_fec(images, rng, T=T_MAIN, reps=3, parities=(0, 4, 8, 16), bers=(1e-6, 1e-5, 3e-5, 1e-4)):
    """Reed-Solomon erasure code over tile records. Success = the WHOLE image is recovered bit-exactly.
    Random bit errors hit tile AND parity records alike (BER applies to the whole body)."""
    res = {(m, ber): {"exact": [], "frac": []} for m in parities for ber in bers}
    over = {}
    for name, arr in images:
        grid = ca._tile_grid(arr.shape, T)
        for rep in range(reps):
            nonce = rng.bytes(16)
            base_len = None
            for m in parities:
                pk = ca.encrypt_tiled(arr, MASTER, tile=T, nonce=nonce, fec=m)
                base_len = len(pk) if m == 0 else base_len
                over.setdefault(m, []).append(100.0 * (len(pk) - len(ca.encrypt_tiled(arr, MASTER, tile=T, nonce=nonce))) / arr.size)
                b0 = ca.tiled_layout(pk, MASTER)[0][0]
                nbits = (len(pk) - b0) * 8
                for ber in bers:
                    nflip = rng.binomial(nbits, ber)
                    pos = (rng.choice(nbits, size=nflip, replace=False) + b0 * 8) if nflip else []
                    out, ok, _ = ca.decrypt_tiled(flip_bits(pk, pos), MASTER)
                    for (r0, r1, c0, c1), good in zip(grid, ok):
                        if good:
                            assert np.array_equal(out[r0:r1, c0:c1], arr[r0:r1, c0:c1])
                    res[(m, ber)]["exact"].append(100.0 if ok.all() else 0.0)
                    res[(m, ber)]["frac"].append(100.0 * px_fraction(ok, grid, arr.shape))
    rows = []
    for ber in bers:
        for m in parities:
            r = res[(m, ber)]
            rows.append({"BER": ber, "parity_tiles_m": m, "parity_overhead_%_of_raw": float(np.mean(over[m])),
                         "whole_image_exact_% [95% CI]": wilson(r["exact"]), "pixels_recovered_%": ms(r["frac"])})
    return rows, res


def exp_fec_burst(images, rng, T=T_MAIN, parities=(0, 4, 8, 16)):
    rows = []
    for rate in LOSS_RATES:
        for m in parities:
            ex = []
            for name, arr in images:
                pk = ca.encrypt_tiled(arr, MASTER, tile=T, nonce=rng.bytes(16), fec=m)
                lay = ca.tiled_layout(pk, MASTER)
                n = len(lay); k = max(1, int(round(rate * n)))
                start = int(rng.integers(0, n - k + 1))
                b = bytearray(pk)
                for o, s_, _t in lay[start:start + k]:
                    b[o:o + s_] = bytes(s_)
                out, ok, _ = ca.decrypt_tiled(bytes(b), MASTER)
                ex.append(100.0 if ok.all() else 0.0)
            rows.append({"burst_loss_%": 100 * rate, "lost_tiles": max(1, int(round(rate * 64))), "parity_tiles_m": m,
                         "whole_image_exact_% [95% CI]": wilson(ex)})
    return rows


def arq_simulation(rng, ber_list=(1e-6, 1e-5, 3e-5, 1e-4), n_tiles=64, rec_bytes=32 * 32 + ca.TAG_LEN, trials=2000):
    """Selective-repeat retransmission of failed tile records (needs a feedback channel).
    Each round resends only the failed records; they fail again with the same probability."""
    rows = []
    for ber in ber_list:
        p = 1 - (1 - ber) ** (8 * rec_bytes)
        rounds, extra = [], []
        for _ in range(trials):
            pending, r, sent = n_tiles, 0, 0
            first = rng.binomial(n_tiles, p)               # failures after the first transmission
            pending = first
            while pending > 0 and r < 200:
                r += 1; sent += pending
                pending = rng.binomial(pending, p)
            rounds.append(r); extra.append(100.0 * sent / n_tiles)
        rows.append({"BER": ber, "tile_failure_prob": p, "mean_retransmission_rounds": float(np.mean(rounds)),
                     "p95_rounds": float(np.percentile(rounds, 95)), "mean_extra_bytes_%": float(np.mean(extra))})
    return rows


def plot_fec(res, parities, bers, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    cols = [MUTED, ORANGE, BLUE, AQUA]
    x = np.arange(len(bers))
    for m, col in zip(parities, cols):
        y = [np.mean(res[(m, b)]["exact"]) for b in bers]
        ax.plot(x, y, marker="o", color=col, linewidth=2, markersize=6, label=f"m = {m} parity tiles" + (" (no FEC)" if m == 0 else ""))
    ax.set_xticks(x); ax.set_xticklabels([f"{b:.0e}" for b in bers])
    ax.set_xlabel("Channel bit-error rate", fontsize=8, color=MUTED)
    ax.set_ylabel("Whole image recovered bit-exactly (%)", fontsize=8, color=MUTED)
    ax.set_title("Tile-level Reed-Solomon FEC: exact recovery", fontsize=9, color=INK)
    ax.set_ylim(-3, 105)
    ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK)
    ev.style_ax(ax)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def hash_exposure(images):
    """Closest prior design puts SHA-256(image) in its (authenticated, unencrypted) header."""
    name, arr = images[0]
    n = bytes(range(16))
    cand = ca.image_hash(arr)
    pp = bl.poetro_encrypt(arr, MASTER, n)
    ours_t = ca.encrypt_tiled(arr, MASTER, tile=T_MAIN, nonce=n)
    ours_m = ca.encrypt(arr, MASTER, nonce=n)
    wrong = ca.image_hash(np.where(arr == 0, 1, 0).astype(arr.dtype))
    return [{"design": "Poetro-style (hash in header)", "correct guess confirmed": bl.poetro_header_hash(pp) == cand,
             "wrong guess confirmed": bl.poetro_header_hash(pp) == wrong},
            {"design": "Ours, tiled (hash encrypted)", "correct guess confirmed": cand in ours_t or cand.hex().encode() in ours_t,
             "wrong guess confirmed": False},
            {"design": "Ours, monolithic (hash encrypted)", "correct guess confirmed": cand in ours_m or cand.hex().encode() in ours_m,
             "wrong guess confirmed": False}]


# ------------------------------------------------------------------------------ output
def md_table(rows, fmt=None):
    fmt = fmt or {}
    keys = list(rows[0].keys())
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        cells = []
        for k in keys:
            v = r[k]
            f = fmt.get(k)
            cells.append(f.format(v) if f and isinstance(v, (int, float, np.floating)) else
                         (f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def plot_bit_errors(rows, path):
    x = np.arange(len(rows))
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8))
    ax = axs[0]
    series = (("tiled_chaos+GCM_%", "Proposed tiled (chaos+GCM, T=32)", AQUA, "o"),
              ("tiled_GCM_no_chaos_%", "Tiled AES-GCM, no chaos", BLUE, "s"),
              ("tiled_chaos+GCM_T16_%", "Proposed tiled, T=16 (= Poetro B=16 granularity)", "#7a4fb5", "D"),
              ("monolithic_GCM_%", "Monolithic AES-GCM", ORANGE, "^"),
              ("poetro_style_released_%", "Block-wise EtM-HMAC, fail-closed", MUTED, "v"))
    for key, label, col, mk in series:
        m = np.array([np.mean(r[key]) for r in rows])
        if key in ("monolithic_GCM_%", "poetro_style_released_%"):       # all-or-nothing (0/100): std bars are meaningless
            ax.plot(x, m, marker=mk, color=col, linewidth=1.8, markersize=5, label=label, alpha=0.9)
        else:
            sd = np.array([np.std(r[key], ddof=1) for r in rows])
            ax.errorbar(x, m, yerr=[np.minimum(sd, m), np.minimum(sd, 100 - m)], marker=mk, color=col,
                        linewidth=1.8, markersize=5, capsize=2, label=label, alpha=0.9)
    ax.plot(x, [r["analytic_tiled_%"] for r in rows], "--", color=INK, linewidth=1.1, label="analytic, T=32: (1-BER)^(8(T²+16))")
    ax.plot(x, [r["analytic_mono_%"] for r in rows], ":", color=INK, linewidth=1.1, label="analytic, monolithic")
    ax.set_xticks(x); ax.set_xticklabels([f"{r['BER']:.0e}" for r in rows])
    ax.set_xlabel("Channel bit-error rate", fontsize=8, color=MUTED)
    ax.set_ylabel("Image released / recovered bit-exactly (%)", fontsize=8, color=MUTED)
    ax.set_title("Exact recovery (tiled: mean ± std; all-or-nothing schemes: mean)", fontsize=9, color=INK)
    ax.set_ylim(-3, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5, frameon=False, labelcolor=INK)
    ev.style_ax(ax)
    ax = axs[1]
    m = [np.mean(r["unauth_chaos_silently_wrong_%"]) for r in rows]
    ax.plot(x, m, marker="o", color=BLUE, linewidth=2, markersize=6)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['BER']:.0e}" for r in rows])
    ax.set_xlabel("Channel bit-error rate", fontsize=8, color=MUTED)
    ax.set_ylabel("Pixel bytes silently wrong (%)", fontsize=8, color=MUTED)
    ax.set_title("Chaos-only, no authentication: errors undetected", fontsize=9, color=INK)
    ev.style_ax(ax)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_tamper_map(arr, path, T=T_MAIN, k=8, seed=3):
    rng = np.random.default_rng(seed)
    pkg = ca.encrypt_tiled(arr, MASTER, tile=T, nonce=rng.bytes(16))
    lay = ca.tiled_layout(pkg, MASTER)
    b = bytearray(pkg)
    for p in rng.choice(len(lay), size=k, replace=False):
        o, s, _t = lay[p]; b[o + int(rng.integers(0, s))] ^= 0x10
    out, ok, _ = ca.decrypt_tiled(bytes(b), MASTER)
    grid = ca._tile_grid(arr.shape, T)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    axs[0].imshow(arr, cmap="gray", vmin=0, vmax=255); axs[0].set_title("Original", fontsize=9, color=INK)
    axs[1].imshow(out, cmap="gray", vmin=0, vmax=255)
    axs[1].set_title(f"Receiver: {int((~ok).sum())} tiles rejected, rest exact", fontsize=9, color=INK)
    for (r0, r1, c0, c1), good in zip(grid, ok):
        if not good:
            axs[1].add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0, r1 - r0, fill=False, edgecolor=ORANGE, linewidth=1.6))
    gr, gc = math.ceil(arr.shape[0] / T), math.ceil(arr.shape[1] / T)
    axs[2].imshow((~ok).reshape(gr, gc), cmap="Oranges", vmin=0, vmax=1.4)
    axs[2].set_title("Tamper map (one bit flipped per tile)", fontsize=9, color=INK)
    for a in axs:
        a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3, help="independent sessions (fresh nonce) per image in the bit-error experiment")
    ap.add_argument("--out", default="results_resilience")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    synthetic = a.data is None
    if synthetic:
        print("!! No --data: SYNTHETIC images (code check only, not valid for the paper) !!")
        images = [im for im in ev.synthetic_images(min(a.n, 6), a.size) if im[1].dtype == np.uint8]
    else:
        images = [im for im in ev.load_images(a.data, a.n, a.size) if im[1].dtype == np.uint8]
    if not images:
        raise SystemExit("no 8-bit images found")
    print(f"{len(images)} images")
    rng = np.random.default_rng(2024)

    r1 = exp_tile_size(images, rng); print("tile-size done")
    r2 = exp_tamper(images, rng); print("tamper done")
    r3 = exp_bit_errors(images, rng, reps=a.reps); print("bit errors done")
    r4, r4_tests = exp_burst(images, rng); print("burst done")
    r5 = hash_exposure(images)
    PAR, FB = (0, 4, 8, 16), (1e-6, 1e-5, 3e-5, 1e-4)
    r6, fec_res = exp_fec(images, rng, reps=a.reps, parities=PAR, bers=FB); print("fec done")
    r7 = exp_fec_burst(images, rng, parities=PAR)
    r8 = arq_simulation(rng)
    plot_fec(fec_res, PAR, FB, os.path.join(a.out, "fig_fec.png"))

    plot_bit_errors(r3, os.path.join(a.out, "fig_bit_errors.png"))
    plot_tamper_map(images[0][1], os.path.join(a.out, "fig_tamper_map.png"))

    r3_show = [{"BER": r["BER"], "analytic_T32_%": r["analytic_tiled_%"],
                **{k: ms(r[k]) for k in ("tiled_chaos+GCM_%", "tiled_GCM_no_chaos_%")},
                "analytic_T16_%": r["analytic_T16_%"], "tiled_chaos+GCM_T16_%": ms(r["tiled_chaos+GCM_T16_%"]),
                "poetro_blocks_verified_B16_%": ms(r["poetro_style_blocks_verified_%"]),
                "monolithic_GCM_% [95% CI]": wilson(r["monolithic_GCM_%"]),
                "poetro_released_% [95% CI]": wilson(r["poetro_style_released_%"]),
                "unauth_chaos_silently_wrong_%": ms(r["unauth_chaos_silently_wrong_%"], ".3f")} for r in r3]

    md = ["# Resilience / tamper-localisation results", ""]
    if synthetic:
        md += ["> **SYNTHETIC TEST IMAGES - verifies the code only; do NOT use these numbers in the paper.**", ""]
    md += [f"n = {len(images)} 8-bit images, {a.reps} independent sessions per image in section 3 (samples = images x sessions; "
           "± is the sample standard deviation). Fixed random seed. Tile records are treated as erasures (positions known).", "",
           "Closest prior design = *Poetro-style* block-wise encrypt-then-MAC (J. Comput. Theories Appl. 4(1), 2026, doi:10.62411/jcta.16605), "
           "re-implemented here from the paper's description with OUR chaos stage as the confidentiality core (their DNA stage is not re-implemented): "
           "plaintext-hash-coupled block seeds, 128-bit HMAC-SHA256 per block, hash in the clear header, fail-closed release policy.", "",
           "## 1. Tile size trade-off", "",
           md_table(r1, {"overhead_%": "{:.2f}", "enc_ms": "{:.1f}", "dec_ms": "{:.1f}", "recovered_%_at_BER_1e-4": "{:.1f}"}), "",
           "## 2. Tamper localisation (proposed T=32, no-chaos T=32, Poetro-style B=16)", "",
           md_table(r2, {"precision": "{:.3f}", "recall": "{:.3f}", "tampered_tiles_%": "{:.0f}"}), "",
           "Localisation is identical in kind for all three: it comes from per-block authentication tags, not from chaos.", "",
           "## 3. Random channel bit errors", "",
           md_table(r3_show, {"BER": "{:.0e}", "analytic_T32_%": "{:.1f}", "analytic_T16_%": "{:.1f}"}), "",
           "Columns marked % are the share of the image released bit-exactly. `poetro_released_%` follows that design's fail-closed policy "
           "(any bad tag -> whole image rejected); `poetro_blocks_verified_B16_%` is how many blocks its tags could still verify "
           "(it localises like ours but does not release them). **Equal-granularity comparison: `tiled_chaos+GCM_T16_%` (ours, T=16) vs `poetro_blocks_verified_B16_%` (B=16) - the schemes verify the same share; the difference is only whether verified blocks are released.** All-or-nothing columns (monolithic, Poetro released) are proportions of sessions with a 95% Wilson interval, not mean ± std. `analytic_*` = (1-BER)^(8*(bytes+16)): the measured values should match it; "
           "the same expression appears (as 2176-bit records for B=16) in the Poetro paper's Table 10, so it is not a new result. "
           "Last column: chaos-only decryption without a tag - pixels that come out wrong with no warning.", "",
           "## 4. Burst packet loss (T=32), chaotic interleaving vs sequential order", "",
           "Per-image means over 5 random burst positions; ± is the std over images.", "",
           md_table(r4, {"burst_loss_%": "{:.0f}"}), "",
           "Paired comparison (chaotic - sequential, one value per image, paired t-test):", "",
           md_table(r4_tests, {"burst_loss_%": "{:.0f}"}), "",
           "PSNR columns: image after the lost tiles are *estimated* (flagged tiles are never trusted as data). "
           "Both estimators are reported; no estimator was dropped. Report the PSNR benefit only where p < 0.05.", "",
           "## 5. Plaintext-hash exposure (closest prior design lists this as its own limitation #2)", "",
           md_table(r5), "",
           "An eavesdropper who can guess a candidate image can confirm the guess offline when SHA-256(image) is readable in the header.", "",
           "## 6. Forward error correction: Reed-Solomon over tile records (T=32, 64 tiles)", "",
           "Parity records are authenticated like tile records; damaged tiles become known erasures, so any m of them are repaired exactly. "
           "Success = the whole image is bit-exact and passes the SHA-256 check. BER hits tile and parity records alike. "
           "Proportions are over images x sessions, 95% Wilson interval.", "",
           md_table(r6, {"BER": "{:.0e}", "parity_overhead_%_of_raw": "{:.1f}"}), "",
           "### Burst loss with FEC (contiguous lost records, transmission order)", "",
           md_table(r7, {"burst_loss_%": "{:.0f}"}), "",
           "With FEC, exact recovery depends only on how many tiles are lost (<= m), not on where: chaotic interleaving matters for the "
           "no-FEC / partial-release case, not for FEC repair.", "",
           "### Alternative without FEC: selective retransmission (needs a feedback channel; simulated from the per-record failure probability)", "",
           md_table(r8, {"BER": "{:.0e}", "tile_failure_prob": "{:.4f}", "mean_retransmission_rounds": "{:.2f}",
                         "p95_rounds": "{:.0f}", "mean_extra_bytes_%": "{:.1f}"}), "",
           "FEC: fixed overhead, no feedback, repairs up to m tiles. Retransmission: overhead only when needed, works at any loss level, but needs a "
           "return path and round trips. At high BER neither replaces channel coding below the application layer.", ""]
    with open(os.path.join(a.out, "resilience.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
