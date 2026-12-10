"""
evaluate.py - full experimental evaluation for the paper.

Usage
-----
  python evaluate.py --data path/to/xray_folder --n 100 --size 256 --out results
  python evaluate.py                      # no --data: runs on built-in SYNTHETIC test images
                                          # (for checking the code only - NOT for paper results)

Accepted inputs in --data: .png .jpg .jpeg .bmp .tif (converted to 8-bit grayscale) and
.dcm (needs pydicom; pixel data kept at its native 8/16-bit depth).
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chaos_aes as ca
import baselines as bl
import metrics as mt

MASTER = bytes(range(32))          # fixed demo master key (research code only)
FIXED_NONCE = bytes(range(16))

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ----------------------------------------------------------------------------- data loading
def load_images(data_dir, n, size):
    paths = []
    if data_dir:
        for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"):
            paths += glob.glob(os.path.join(data_dir, "**", f"*.{ext}"), recursive=True)
            paths += glob.glob(os.path.join(data_dir, "**", f"*.{ext.upper()}"), recursive=True)
        paths = sorted(set(paths))
        rng = np.random.default_rng(0)
        if len(paths) > n:
            paths = [paths[i] for i in sorted(rng.choice(len(paths), n, replace=False))]
    imgs = []
    for p in paths:
        try:
            if p.lower().endswith(".dcm"):
                import pydicom
                a = pydicom.dcmread(p).pixel_array
                if str(a.dtype) not in ca.SUPPORTED_DTYPES:
                    a = a.astype(np.uint16)
            else:
                from PIL import Image
                im = Image.open(p).convert("L")
                if size:
                    im = im.resize((size, size))
                a = np.asarray(im, dtype=np.uint8)
            imgs.append((os.path.basename(p), a))
        except Exception as e:
            print(f"skip {p}: {e}")
    return imgs


def synthetic_images(n, size):
    """Stand-ins for testing the code. They are NOT medical data."""
    import skimage.data as sd
    from skimage.transform import resize
    base = {"phantom": sd.shepp_logan_phantom(), "camera": sd.camera().astype(float) / 255,
            "moon": sd.moon().astype(float) / 255}
    rng = np.random.default_rng(1)
    out = []
    i = 0
    while len(out) < n:
        for name, a in base.items():
            r = resize(a, (size, size), anti_aliasing=True)
            r = np.clip(r + rng.normal(0, 0.01 * (i % 4), r.shape), 0, 1)
            out.append((f"{name}_{i}", (r * 255).astype(np.uint8)))
            i += 1
            if len(out) >= n:
                break
    out.append(("synthetic_16bit", (np.clip(resize(base['phantom'], (size, size)) * 4095, 0, 4095)).astype(np.uint16)))
    return out


# ----------------------------------------------------------------------------- experiments
def flip_one_pixel(arr, seed):
    rng = np.random.default_rng(seed)
    out = arr.copy()
    i, j = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
    out[i, j] = out[i, j] ^ 1                       # flip the least significant bit of one pixel
    return out


def per_image_metrics(name, arr, idx):
    rows = []
    mod = flip_one_pixel(arr, idx)
    for vname, fn in bl.VARIANTS.items():
        c1 = fn(arr, MASTER, FIXED_NONCE)
        c2 = fn(mod, MASTER, FIXED_NONCE)
        img2d = mt.as_2d(c1, arr.shape)
        corr = mt.adjacent_correlation(img2d)
        chi2, pval = mt.chi_square(c1)
        npcr, uaci = mt.npcr_uaci(c1, c2)
        rows.append({"image": name, "dtype": str(arr.dtype), "variant": vname,
                     "entropy": mt.entropy(c1), "chi2_p": pval,
                     "corr_H": corr["H"], "corr_V": corr["V"], "corr_D": corr["D"],
                     "NPCR": npcr, "UACI": uaci})
    return rows


def lossless_test(images):
    ok, ok_t, rows = 0, 0, []
    for name, arr in images:
        pkg = ca.encrypt(arr, MASTER)
        out, _ = ca.decrypt(pkg, MASTER)
        exact = bool(np.array_equal(out, arr)) and out.dtype == arr.dtype and out.shape == arr.shape
        out_t, mask, _ = ca.decrypt_tiled(ca.encrypt_tiled(arr, MASTER), MASTER)
        exact_t = bool(mask.all() and np.array_equal(out_t, arr)) and out_t.dtype == arr.dtype
        ok += exact
        ok_t += exact_t
        rows.append({"image": name, "bit_exact": exact, "bit_exact_tiled": exact_t,
                     "max_abs_diff": int(np.abs(out.astype(np.int64) - arr).max())})
    return ok, ok_t, rows


def security_tests(arr):
    res = {}
    pkg = ca.encrypt(arr, MASTER)

    def rejected(fn):
        try:
            fn()
            return False
        except ca.AuthenticationError:
            return True

    wrong = bytearray(MASTER); wrong[0] ^= 1
    res["wrong_key_(1_bit)_rejected"] = rejected(lambda: ca.decrypt(pkg, bytes(wrong)))
    t = bytearray(pkg); t[-40] ^= 1
    res["ciphertext_bitflip_rejected"] = rejected(lambda: ca.decrypt(bytes(t), MASTER))
    t = bytearray(pkg); t[12] ^= 1
    res["header_bitflip_rejected"] = rejected(lambda: ca.decrypt(bytes(t), MASTER))
    t = bytearray(pkg); hlen = int.from_bytes(pkg[:4], "big"); t[4 + hlen + 5] ^= 1
    res["encrypted_hash_bitflip_rejected"] = rejected(lambda: ca.decrypt(bytes(t), MASTER))
    res["truncated_package_rejected"] = rejected(lambda: ca.decrypt(pkg[:-100], MASTER))

    # Same image encrypted twice -> different ciphertexts (fresh random nonce each time)
    c_a = ca.ciphertext_bytes(ca.encrypt(arr, MASTER))
    c_b = ca.ciphertext_bytes(ca.encrypt(arr, MASTER))
    res["same_image_twice_NPCR_%"] = mt.npcr_uaci(c_a, c_b)[0]

    # Chaos-stage key sensitivity: flip ONE bit of the master key, invert only the chaos stage
    arr_c = np.ascontiguousarray(arr)
    H = ca.image_hash(arr_c)
    _, seeds, _ = ca.derive_session(MASTER, FIXED_NONCE, H)
    _, seeds_bad, _ = ca.derive_session(bytes(wrong), FIXED_NONCE, H)
    data = ca._to_bytes(arr_c)
    scr = ca.chaos_forward(data, seeds)
    rec_bad = ca.chaos_inverse(scr, seeds_bad)
    res["chaos_stage_wrong_key_bytes_matching_%"] = 100.0 * float((rec_bad == data).mean())
    res["chaos_stage_correct_key_bytes_matching_%"] = 100.0 * float((ca.chaos_inverse(scr, seeds) == data).mean())

    # Degenerate inputs (chosen-plaintext style): all-black / all-white
    for label, val in (("all_black", 0), ("all_white", 255)):
        flat = np.full(arr.shape, val, dtype=np.uint8)
        c = ca.ciphertext_bytes(ca.encrypt(flat, MASTER))
        res[f"{label}_cipher_entropy"] = mt.entropy(c)
        res[f"{label}_cipher_chi2_p"] = mt.chi_square(c)[1]
    return res


def lyapunov_check(n_keys=200, n_iter=4000):
    """Fraction of random keys whose derived Logistic/Sine parameters give a positive Lyapunov exponent."""
    rng = np.random.default_rng(7)
    out = {}
    for kind in ("logistic", "sine"):
        pos, vals = 0, []
        for _ in range(n_keys):
            seeds = rng.bytes(32)
            x0, r = ca.derive_map_params(b"perm" if kind == "logistic" else b"diff", seeds, kind)
            x, acc = x0, 0.0
            for _ in range(500):
                x = r * x * (1 - x) if kind == "logistic" else r * ca.sin_pi(x)
            for _ in range(n_iter):
                if kind == "logistic":
                    d = abs(r * (1 - 2 * x)); x = r * x * (1 - x)
                else:
                    d = abs(r * math.pi * math.cos(math.pi * x)); x = r * ca.sin_pi(x)
                acc += math.log(d if d > 1e-300 else 1e-300)
            lam = acc / n_iter
            vals.append(lam); pos += lam > 0
        out[kind] = {"keys_tested": n_keys, "fraction_positive_lyapunov": pos / n_keys,
                     "mean_lyapunov": float(np.mean(vals)), "min_lyapunov": float(np.min(vals))}
    return out


def timing_test(sizes=(128, 256, 512), reps=3):
    import skimage.data as sd
    from skimage.transform import resize
    base = sd.camera().astype(float) / 255
    rows = []
    for s in sizes:
        arr = (resize(base, (s, s)) * 255).astype(np.uint8)
        for vname in ("AES-GCM", "Dual chaos + SHA-256 key (no AES)", bl.PROPOSED):
            fn = bl.VARIANTS[vname]
            ts = []
            for _ in range(reps):
                t = time.perf_counter(); fn(arr, MASTER, FIXED_NONCE); ts.append(time.perf_counter() - t)
            rows.append({"size": f"{s}x{s}", "method": vname, "encrypt_ms_median": 1000 * float(np.median(ts))})
        ts_e, ts_d = [], []
        for _ in range(reps):
            t = time.perf_counter(); pkg = ca.encrypt(arr, MASTER); ts_e.append(time.perf_counter() - t)
            t = time.perf_counter(); ca.decrypt(pkg, MASTER); ts_d.append(time.perf_counter() - t)
        rows.append({"size": f"{s}x{s}", "method": "Proposed: full encrypt() API",
                     "encrypt_ms_median": 1000 * float(np.median(ts_e))})
        rows.append({"size": f"{s}x{s}", "method": "Proposed: full decrypt() API",
                     "encrypt_ms_median": 1000 * float(np.median(ts_d))})
        ts_e, ts_d = [], []
        for _ in range(reps):
            t = time.perf_counter(); pkg = ca.encrypt_tiled(arr, MASTER); ts_e.append(time.perf_counter() - t)
            t = time.perf_counter(); ca.decrypt_tiled(pkg, MASTER); ts_d.append(time.perf_counter() - t)
        rows.append({"size": f"{s}x{s}", "method": "Proposed-T (T=32): encrypt_tiled()",
                     "encrypt_ms_median": 1000 * float(np.median(ts_e))})
        rows.append({"size": f"{s}x{s}", "method": "Proposed-T (T=32): decrypt_tiled()",
                     "encrypt_ms_median": 1000 * float(np.median(ts_d))})
    return rows


# ----------------------------------------------------------------------------- reporting
def mean_std(vals):
    v = np.array([x for x in vals if not (isinstance(x, float) and math.isnan(x))], dtype=float)
    return f"{v.mean():.4f} ± {v.std():.4f}" if len(v) else "n/a"


def summary_table(rows, dtype):
    sel = [r for r in rows if r["dtype"] == dtype]
    if not sel:
        return ""
    lines = [f"### {dtype} images (n = {len(set(r['image'] for r in sel))})", "",
             "| Method | Entropy | Corr H | Corr V | Corr D | NPCR % | UACI % | Chi² pass-rate |",
             "|---|---|---|---|---|---|---|---|"]
    for v in bl.VARIANTS:
        rs = [r for r in sel if r["variant"] == v]
        cp = 100.0 * np.mean([r["chi2_p"] > 0.05 for r in rs])
        lines.append(f"| {v} | {mean_std([r['entropy'] for r in rs])} | {mean_std([r['corr_H'] for r in rs])} | "
                     f"{mean_std([r['corr_V'] for r in rs])} | {mean_std([r['corr_D'] for r in rs])} | "
                     f"{mean_std([r['NPCR'] for r in rs])} | {mean_std([r['UACI'] for r in rs])} | {cp:.0f}% |")
    return "\n".join(lines)


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_histograms(arr, out):
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
    orig = mt.plaintext_view(arr)
    c_ecb = bl.aes_ecb(arr, MASTER, FIXED_NONCE)
    c_pro = bl.VARIANTS[bl.PROPOSED](arr, MASTER, FIXED_NONCE)
    panels = [("Original", orig, BLUE), ("AES-ECB (fixed key)", mt.as_2d(c_ecb, arr.shape), ORANGE),
              ("Proposed hybrid", mt.as_2d(c_pro, arr.shape), AQUA)]
    for k, (title, img, col) in enumerate(panels):
        axs[0, k].imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto")
        axs[0, k].set_title(title, fontsize=10, color=INK)
        axs[0, k].axis("off")
        h = np.bincount(img.ravel(), minlength=256)
        axs[1, k].bar(np.arange(256), h, width=1.0, color=col)
        style_ax(axs[1, k])
        axs[1, k].set_ylim(0, h.max() * 1.18)
        axs[1, k].set_xlabel("Byte value", fontsize=8, color=MUTED)
        if k == 0:
            axs[1, k].set_ylabel("Count", fontsize=8, color=MUTED)
        axs[1, k].text(0.98, 0.95, f"entropy {mt.entropy(img):.4f}", transform=axs[1, k].transAxes,
                       ha="right", va="top", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_ablation(rows, out):
    sel = [r for r in rows if r["dtype"] == "uint8"] or rows
    names = list(bl.VARIANTS)
    npcr = [np.mean([r["NPCR"] for r in sel if r["variant"] == v]) for v in names]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    colors = [AQUA if v.startswith("Proposed") else BLUE for v in names]
    y = np.arange(len(names))[::-1]
    ax.barh(y, npcr, height=0.62, color=colors)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8, color=INK)
    ax.axvline(99.6094, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(99.6, len(names) - 0.3, "ideal 99.61", fontsize=7, color=MUTED, ha="right", va="bottom")
    for yi, v in zip(y, npcr):
        ax.text(v + 0.8, yi, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 112); ax.set_xlabel("NPCR (%) - one-pixel change, same key and nonce", fontsize=8, color=MUTED)
    style_ax(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder of images / DICOM files")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--size", type=int, default=256, help="resize non-DICOM images to size x size (0 = keep)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.data:
        images = load_images(a.data, a.n, a.size)
        synthetic = False
    else:
        print("!! No --data given: using SYNTHETIC images (code check only, not valid for the paper) !!")
        images = synthetic_images(min(a.n, 12), a.size or 256)
        synthetic = True
    if not images:
        raise SystemExit("no images found")
    print(f"{len(images)} images loaded")

    rows = []
    for i, (name, arr) in enumerate(images):
        rows += per_image_metrics(name, arr, i)
        if (i + 1) % 10 == 0:
            print(f"  metrics {i + 1}/{len(images)}")
    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "metrics_per_image.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    ok, ok_t, lrows = lossless_test(images)
    sec = security_tests(images[0][1])
    lyap = lyapunov_check()
    timing = [] if a.skip_timing else timing_test()

    plot_histograms(images[0][1], os.path.join(a.out, "fig_histograms.png"))
    plot_ablation(rows, os.path.join(a.out, "fig_ablation_npcr.png"))

    md = ["# Evaluation results", ""]
    if synthetic:
        md += ["> **SYNTHETIC TEST IMAGES - these numbers verify the code only and must NOT be used in the paper.**", ""]
    md += [f"## Lossless recovery\n\nMonolithic: {ok}/{len(images)} images recovered bit-exact "
           f"(max abs pixel difference = {max(r['max_abs_diff'] for r in lrows)}). "
           f"Tiled (T=32): {ok_t}/{len(images)} bit-exact.", ""]
    for dt in ("uint8", "uint16"):
        t = summary_table(rows, dt)
        if t:
            md += [t, ""]
    md += ["NPCR/UACI use the standard differential set-up: same key and nonce, one pixel's LSB flipped. "
           "Metrics are computed on cipher *bytes*.", ""]
    md += ["## Security tests (first image)", "", "| Test | Result |", "|---|---|"]
    md += [f"| {k} | {v if not isinstance(v, float) else round(v, 4)} |" for k, v in sec.items()]
    md += ["", "## Chaotic parameter validation (Lyapunov exponent over random keys)", "",
           "| Map | Keys tested | Fraction with positive exponent | Mean | Min |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['keys_tested']} | {v['fraction_positive_lyapunov']:.3f} | {v['mean_lyapunov']:.3f} | {v['min_lyapunov']:.3f} |"
           for k, v in lyap.items()]
    if timing:
        md += ["", "## Timing (this machine, pure-Python chaos + OpenSSL AES; median of 3)", "",
               "| Size | Method | ms |", "|---|---|---|"]
        md += [f"| {r['size']} | {r['method']} | {r['encrypt_ms_median']:.1f} |" for r in timing]
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(a.out, "security_tests.json"), "w") as f:
        json.dump({"security": sec, "lyapunov": lyap, "lossless": f"{ok}/{len(images)}", "lossless_tiled": f"{ok_t}/{len(images)}"}, f, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
