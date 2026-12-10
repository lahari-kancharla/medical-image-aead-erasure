"""
evaluate_attacks.py - image-quality metrics, randomness tests and cryptanalysis of the proposed scheme.

Usage
-----
  python evaluate_attacks.py --data path/to/xray_folder --n 100 --attack-n 20 --size 256 --out results_attacks
  python evaluate_attacks.py                     # no --data: SYNTHETIC test images (code check only, NOT paper results)

What it measures (standard in the image-encryption literature)
  1. Image quality:   MSE, PSNR, SSIM  (plain vs cipher, plain vs decrypted, plain vs wrong-key decryption)
  2. Entropy:         global Shannon entropy and the local Shannon entropy test (Wu et al., 2013)
  3. Histogram:       histogram figure, histogram variance, chi-square uniformity test
  4. Correlation:     adjacent-pixel correlation (H, V, D) and scatter plots
  5. Differential:    NPCR and UACI with the Wu-Noonan-Agaian critical values; key and nonce sensitivity
  6. Key space:       key-space size and brute-force estimate
  7. Attacks:         ciphertext-only (statistics), known/chosen plaintext (degenerate images, keystream reuse),
                      chosen-ciphertext / tampering (bit flip, swap, splice, truncation, header, replay),
                      noise attack and data-cut (occlusion) attack, with and without FEC.
Writes attacks_report.md, attacks_results.json and figures into --out.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from skimage.metrics import structural_similarity

import chaos_aes as ca
import baselines as bl
import metrics as mt
from evaluate import load_images, synthetic_images, MASTER, FIXED_NONCE

PROPOSED = "Proposed-T (tiled hybrid, T=32)"
TILE = 32


# ----------------------------------------------------------------------------- helpers
def mse_psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return mse, (math.inf if mse == 0 else 10 * math.log10(255.0 ** 2 / mse))


def ssim(a, b):
    return float(structural_similarity(a, b, data_range=255))


def fmt(vals, nd=4):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return "n/a" if len(v) == 0 else f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def fmt_psnr(vals):
    v = np.asarray(vals, dtype=float)
    fin = v[np.isfinite(v)]
    ninf = int((~np.isfinite(v)).sum())
    if ninf == len(v):
        return "∞ (bit-exact)"
    s = f"{fin.mean():.2f} ± {fin.std():.2f}"
    return s + (f" ({ninf}/{len(v)} exact)" if ninf else "")


def cipher_image(arr, key, nonce, tile=TILE, **kw):
    """Tile ciphertexts placed at their tile positions (transmission order switched off) -> a viewable cipher image."""
    pkg = ca.encrypt_tiled(arr, key, tile=tile, nonce=nonce, shuffle=False, **kw)
    data = ca.tiled_ciphertext_bytes(pkg, key)
    out = np.zeros(arr.shape, dtype=np.uint8)
    pos = 0
    for (r0, r1, c0, c1) in ca._tile_grid(arr.shape, tile):
        n = (r1 - r0) * (c1 - c0)
        out[r0:r1, c0:c1] = data[pos:pos + n].reshape(r1 - r0, c1 - c0)
        pos += n
    return out


def ecb_image(arr):
    return mt.as_2d(bl.aes_ecb(arr, MASTER, FIXED_NONCE), arr.shape)[:, :arr.shape[1]]


def npcr_critical(mn, alpha=0.05):
    F = 255.0
    return 100.0 * (F - stats.norm.ppf(1 - alpha) * math.sqrt(F / mn)) / (F + 1)


def uaci_critical(mn, alpha=0.05):
    F = 255.0
    mu = (F + 2) / (3 * F + 3)
    var = ((F + 2) * (F * F + F + 1)) / (18 * (F + 1) ** 2 * F * mn)
    z = stats.norm.ppf(1 - alpha / 2)
    return 100.0 * (mu - z * math.sqrt(var)), 100.0 * (mu + z * math.sqrt(var))


def local_entropy(img2d, k=30, tb=44, seed=0):
    """Local Shannon entropy (Wu et al. 2013): mean entropy of k random blocks of tb*tb = 1936 pixels."""
    rng = np.random.default_rng(seed)
    h, w = img2d.shape
    vals = []
    for _ in range(k):
        r, c = rng.integers(0, h - tb + 1), rng.integers(0, w - tb + 1)
        blk = img2d[r:r + tb, c:c + tb].ravel()
        vals.append(mt.entropy(blk))
    return float(np.mean(vals))


LOCAL_ENT_LO, LOCAL_ENT_HI = 7.901901305, 7.903037329   # alpha = 0.05, k = 30, 1936 pixels (Wu et al., 2013)


def hist_variance(img):
    counts = np.bincount(img.ravel(), minlength=256).astype(float)
    return float(counts.var())


# ----------------------------------------------------------------------------- 1-4: quality, entropy, histogram, correlation
def quality_entropy_hist_corr(images, out):
    rows = []
    for name, arr in images:
        C = cipher_image(arr, MASTER, FIXED_NONCE)
        E = ecb_image(arr)
        pkg = ca.encrypt_tiled(arr, MASTER, nonce=FIXED_NONCE)
        dec, mask, _ = ca.decrypt_tiled(pkg, MASTER)
        # classical "wrong key" test on the chaos stage alone (the full scheme rejects a wrong key outright)
        H = ca.image_hash(np.ascontiguousarray(arr))
        _, seeds, _ = ca.derive_session(MASTER, FIXED_NONCE, H)
        wrong = bytearray(MASTER); wrong[0] ^= 1
        _, seeds_bad, _ = ca.derive_session(bytes(wrong), FIXED_NONCE, H)
        data = ca._to_bytes(np.ascontiguousarray(arr))
        wk = ca.chaos_inverse(ca.chaos_forward(data, seeds), seeds_bad).reshape(arr.shape).astype(np.uint8)
        r = {"image": name}
        for tag, other in (("cipher", C), ("ecb", E), ("decrypted", dec), ("wrongkey", wk)):
            mse, ps = mse_psnr(arr, other)
            r[f"mse_{tag}"], r[f"psnr_{tag}"], r[f"ssim_{tag}"] = mse, ps, ssim(arr, other)
        r["ent_plain"], r["ent_cipher"] = mt.entropy(arr), mt.entropy(C)
        r["lent_plain"], r["lent_cipher"] = local_entropy(arr), local_entropy(C)
        r["chi2_p_cipher"] = mt.chi_square(C)[1]
        r["chi2_p_plain"] = mt.chi_square(arr)[1]
        r["histvar_plain"], r["histvar_cipher"] = hist_variance(arr), hist_variance(C)
        cp, cc = mt.adjacent_correlation(arr), mt.adjacent_correlation(C)
        for d in "HVD":
            r[f"corr_plain_{d}"], r[f"corr_cipher_{d}"] = cp[d], cc[d]
        r["exact"] = bool(mask.all() and np.array_equal(dec, arr))
        rows.append(r)
    # figures (first image)
    name, arr = images[0]
    C, E = cipher_image(arr, MASTER, FIXED_NONCE), ecb_image(arr)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2))
    for k, (img, ttl) in enumerate(((arr, "Plain image"), (E, "AES-ECB cipher (contrast)"), (C, "Proposed cipher image"))):
        axs[0, k].imshow(img, cmap="gray", vmin=0, vmax=255); axs[0, k].set_title(ttl, fontsize=10); axs[0, k].axis("off")
        axs[1, k].hist(img.ravel(), bins=256, range=(0, 255), color="#0B6E78" if k == 2 else "#555555")
        axs[1, k].set_xlabel("pixel value"); axs[1, k].set_ylabel("count")
        axs[1, k].set_title(f"Histogram (entropy {mt.entropy(img):.4f})", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_histogram_analysis.png"), dpi=200); plt.close(fig)
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(2, 2, figsize=(8, 7.5))
    for row, (dr, dc, lab) in enumerate(((0, 1, "horizontal"), (1, 0, "vertical"))):
        for col, (img, ttl) in enumerate(((arr, "plain"), (C, "cipher"))):
            h, w = img.shape
            ys, xs = rng.integers(0, h - dr, 4000), rng.integers(0, w - dc, 4000)
            axs[row, col].scatter(img[ys, xs], img[ys + dr, xs + dc], s=2, color="#B24E10" if col else "#0B6E78")
            axs[row, col].set_title(f"{ttl}, {lab} neighbours", fontsize=10)
            axs[row, col].set_xlabel("pixel"); axs[row, col].set_ylabel("neighbour"); axs[row, col].set_xlim(0, 255); axs[row, col].set_ylim(0, 255)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_correlation_scatter.png"), dpi=200); plt.close(fig)
    return rows


# ----------------------------------------------------------------------------- 5: differential, key and nonce sensitivity
def differential(images, trials):
    fn = bl.VARIANTS[PROPOSED]
    rows = []
    for idx, (name, arr) in enumerate(images):
        mn = arr.shape[0] * arr.shape[1]
        base = fn(arr, MASTER, FIXED_NONCE)
        r = {"image": name, "npcr": [], "uaci": []}
        for t in range(trials):
            rng = np.random.default_rng(1000 * idx + t)
            i, j = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
            mod = arr.copy(); mod[i, j] ^= np.uint8(1 << int(rng.integers(0, 8)))   # flip a random bit of one pixel
            n_, u_ = mt.npcr_uaci(base, fn(mod, MASTER, FIXED_NONCE))
            r["npcr"].append(n_); r["uaci"].append(u_)
        k2 = bytearray(MASTER); k2[0] ^= 1
        r["key_npcr"], r["key_uaci"] = mt.npcr_uaci(base, fn(arr, bytes(k2), FIXED_NONCE))
        n2 = bytearray(FIXED_NONCE); n2[0] ^= 1
        r["nonce_npcr"], r["nonce_uaci"] = mt.npcr_uaci(base, fn(arr, MASTER, bytes(n2)))
        rows.append(r)
    return rows


def decrypt_rejects(pkg, key):
    try:
        _, mask, _ = ca.decrypt_tiled(pkg, key)
        return not bool(mask.any())
    except ca.AuthenticationError:
        return True


def wrong_key_tests(images):
    res = {"wrong_key": 0, "wrong_nonce_header": 0, "n": 0}
    for name, arr in images:
        pkg = ca.encrypt_tiled(arr, MASTER, nonce=FIXED_NONCE)
        k2 = bytearray(MASTER); k2[5] ^= 1
        res["wrong_key"] += decrypt_rejects(pkg, bytes(k2))
        t = bytearray(pkg); hlen = int.from_bytes(pkg[:4], "big"); t[4 + hlen // 2] ^= 1
        res["wrong_nonce_header"] += decrypt_rejects(bytes(t), MASTER)
        res["n"] += 1
    return res


# ----------------------------------------------------------------------------- 7: attacks
def chosen_plaintext(shape, nonces=30):
    rng = np.random.default_rng(5)
    chk = (np.indices(shape).sum(axis=0) % 2 * 255).astype(np.uint8)
    one = np.zeros(shape, dtype=np.uint8); one[shape[0] // 2, shape[1] // 2] = 255
    grad = np.tile(np.arange(shape[1]) % 256, (shape[0], 1)).astype(np.uint8)
    cases = {"all black": np.zeros(shape, np.uint8), "all white": np.full(shape, 255, np.uint8),
             "checkerboard": chk, "single bright pixel": one, "horizontal gradient": grad}
    rows = []
    for label, img in cases.items():
        ent, pv, ch, cv = [], [], [], []
        for k in range(nonces):
            C = cipher_image(img, MASTER, np.random.default_rng(k).bytes(16))
            c = mt.adjacent_correlation(C)
            ent.append(mt.entropy(C)); pv.append(mt.chi_square(C)[1]); ch.append(c["H"]); cv.append(c["V"])
        rows.append({"input": label, "entropy": float(np.mean(ent)), "chi2_fail_pct": 100.0 * float(np.mean(np.array(pv) < 0.05)),
                     "corr_H": float(np.mean(ch)), "corr_V": float(np.mean(cv)), "nonces": nonces})
    return rows


def keystream_reuse(images, pairs=8):
    """Known-plaintext attack when a sender wrongly REUSES key and nonce for two different images.
    Attacker knows (P1, C1), forms K = C1 xor P1 and applies it to C2. Fraction of P2 recovered:"""
    out = {"plain CTR-style (tiled GCM, no image key)": [], "proposed (image-dependent key)": []}
    for a in range(min(pairs, len(images) - 1)):
        (_, p1), (_, p2) = images[a], images[a + 1]
        for label, kw in (("plain CTR-style (tiled GCM, no image key)", dict(image_key=False, chaos=False)),
                          ("proposed (image-dependent key)", dict(image_key=True, chaos=True))):
            c1, c2 = cipher_image(p1, MASTER, FIXED_NONCE, **kw), cipher_image(p2, MASTER, FIXED_NONCE, **kw)
            ks = c1 ^ p1
            out[label].append(100.0 * float(((c2 ^ ks) == p2).mean()))
    return out


def tamper_tests(images):
    names = ["ciphertext bit flip", "two records swapped", "record spliced from another session",
             "truncated package (3 records lost)", "header bit flip", "encrypted-hash bit flip"]
    res = {k: {"detected": 0, "located": 0, "n": 0} for k in names}
    replay = {"accepted": 0, "n": 0}
    for idx, (name, arr) in enumerate(images):
        rng = np.random.default_rng(idx)
        pkg = ca.encrypt_tiled(arr, MASTER, nonce=FIXED_NONCE)
        lay = ca.tiled_layout(pkg, MASTER)               # [(offset, size, tile_index)] in transmission order
        other = images[(idx + 1) % len(images)][1]
        pkg2 = ca.encrypt_tiled(other, MASTER, nonce=bytes(range(1, 17)))
        # 1 ciphertext bit flip in one tile
        p = int(rng.integers(0, len(lay))); off, size, ti = lay[p]
        t = bytearray(pkg); t[off + size // 2] ^= 1
        _, ok, _ = ca.decrypt_tiled(bytes(t), MASTER)
        r = res[names[0]]; r["n"] += 1; r["detected"] += int(not ok.all()); r["located"] += int(set(np.where(~ok)[0]) == {ti})
        # 2 swap two records
        a, b = rng.choice(len(lay), 2, replace=False); (oa, sa, ia), (ob, sb, ib) = lay[a], lay[b]
        t = bytearray(pkg); t[oa:oa + sa], t[ob:ob + sb] = pkg[ob:ob + sb], pkg[oa:oa + sa]
        _, ok, _ = ca.decrypt_tiled(bytes(t), MASTER)
        r = res[names[1]]; r["n"] += 1; r["detected"] += int(not ok.all()); r["located"] += int(set(np.where(~ok)[0]) == {ia, ib})
        # 3 splice a record from another session (same key, different nonce)
        p = int(rng.integers(0, len(lay))); off, size, ti = lay[p]
        t = bytearray(pkg); t[off:off + size] = pkg2[off:off + size]
        _, ok, _ = ca.decrypt_tiled(bytes(t), MASTER)
        r = res[names[2]]; r["n"] += 1; r["detected"] += int(not ok.all()); r["located"] += int(set(np.where(~ok)[0]) == {ti})
        # 4 truncation
        lost = {lay[-k][2] for k in (1, 2, 3)}
        _, ok, _ = ca.decrypt_tiled(pkg[:-3 * lay[-1][1]], MASTER)
        r = res[names[3]]; r["n"] += 1; r["detected"] += int(not ok.all()); r["located"] += int(set(np.where(~ok)[0]) == lost)
        # 5 header bit flip, 6 encrypted hash bit flip (whole package refused)
        hlen = int.from_bytes(pkg[:4], "big")
        for nm, pos in ((names[4], 4 + hlen // 2), (names[5], 4 + hlen + 5)):
            t = bytearray(pkg); t[pos] ^= 1
            r = res[nm]; r["n"] += 1; r["detected"] += int(decrypt_rejects(bytes(t), MASTER)); r["located"] += int(decrypt_rejects(bytes(t), MASTER))
        # replay of an earlier valid package
        _, ok, _ = ca.decrypt_tiled(pkg, MASTER)
        replay["n"] += 1; replay["accepted"] += int(ok.all())
    return res, replay


def corrupt_noise(pkg, start, density, rng):
    t = bytearray(pkg)
    n = max(1, int(round(density * (len(t) - start))))
    for p in rng.choice(np.arange(start, len(t)), n, replace=False):
        t[p] = int(rng.choice([0, 255]))              # salt-and-pepper on ciphertext bytes
    return bytes(t)


def corrupt_cut(pkg, start, stop, frac, rng):
    t = bytearray(pkg)
    cut = int(frac * (stop - start))
    s = int(rng.integers(start, stop - cut + 1))
    t[s:s + cut] = bytes(cut)                           # contiguous block of ciphertext erased (zeros)
    return bytes(t)


def noise_and_cut(images, ms_list, noise_levels, cut_levels):
    """For each image: damage the ciphertext, decrypt in preview mode (m=0) and with FEC (m in ms_list)."""
    res = {}
    for idx, (name, arr) in enumerate(images):
        pk = {0: ca.encrypt_tiled(arr, MASTER, nonce=FIXED_NONCE)}
        for m in ms_list:
            pk[m] = ca.encrypt_tiled(arr, MASTER, nonce=FIXED_NONCE, fec=m)
        c0 = ca._tiled_control(pk[0], MASTER)
        start, stop = c0["body_offset"], len(pk[0])
        scen = [("noise", d) for d in noise_levels] + [("cut", f) for f in cut_levels]
        for kind, lvl in scen:
            seed = 7919 * idx + int(lvl * 1e6)
            def damage(p):
                rng = np.random.default_rng(seed)
                return corrupt_noise(p, start, lvl, rng) if kind == "noise" else corrupt_cut(p, start, stop, lvl, rng)
            rec = res.setdefault((kind, lvl), {"verified": [], "psnr": [], "ssim": [], "silent_wrong": [],
                                               **{f"exact_m{m}": [] for m in ms_list}})
            out, ok, _ = ca.decrypt_tiled(damage(pk[0]), MASTER)
            vm = np.zeros(arr.shape, bool)
            for i, (r0, r1, c0_, c1) in enumerate(ca._tile_grid(arr.shape, TILE)):
                vm[r0:r1, c0_:c1] = ok[i]
            rec["verified"].append(100.0 * float(vm.mean()))
            rec["silent_wrong"].append(100.0 * float(((out != arr) & vm).mean()))   # wrong pixels NOT flagged (must be 0)
            _, ps = mse_psnr(arr, out); rec["psnr"].append(ps); rec["ssim"].append(ssim(arr, out))
            for m in ms_list:
                try:
                    o2, ok2, _ = ca.decrypt_tiled(damage(pk[m]), MASTER)
                    rec[f"exact_m{m}"].append(100.0 * float(ok2.all() and np.array_equal(o2, arr)))
                except ca.AuthenticationError:
                    rec[f"exact_m{m}"].append(0.0)
    return res


# ----------------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--attack-n", type=int, default=20)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="results_attacks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    real = bool(a.data)
    imgs = load_images(a.data, a.n, a.size) if real else synthetic_images(a.n, a.size)
    imgs = [(n, x) for n, x in imgs if x.dtype == np.uint8]
    if not imgs:
        raise SystemExit("no 8-bit images found")
    aimgs = imgs[:a.attack_n]
    t0 = time.time()
    print(f"{len(imgs)} images for statistics, {len(aimgs)} for attacks (data: {'REAL' if real else 'SYNTHETIC - not paper results'})")
    q = quality_entropy_hist_corr(imgs, a.out); print("quality/entropy/histogram/correlation done", round(time.time() - t0))
    d = differential(imgs, a.trials); print("differential done", round(time.time() - t0))
    wk = wrong_key_tests(aimgs)
    cp = chosen_plaintext(imgs[0][1].shape)
    ks = keystream_reuse(imgs)
    tam, replay = tamper_tests(aimgs); print("tamper done", round(time.time() - t0))
    ms_list = [16, 32]
    nc = noise_and_cut(aimgs, ms_list, [1e-5, 1e-4, 1e-3], [1 / 16, 1 / 8, 1 / 4]); print("noise/cut done", round(time.time() - t0))

    rng_c = np.random.default_rng(11)
    ctl = [rng_c.integers(0, 256, imgs[0][1].shape, dtype=np.uint8) for _ in imgs]
    ctl_g = [mt.entropy(x) for x in ctl]; ctl_l = [local_entropy(x, seed=i) for i, x in enumerate(ctl)]
    mn = imgs[0][1].shape[0] * imgs[0][1].shape[1]
    ncrit, (ulo, uhi) = npcr_critical(mn), uaci_critical(mn)
    col = lambda k: [r[k] for r in q]
    allnp = np.array([x for r in d for x in r["npcr"]]); alluc = np.array([x for r in d for x in r["uaci"]])
    secs_per_year = 365.25 * 24 * 3600
    md = ["# Image-quality, randomness and cryptanalysis report", "",
          f"Data: **{'real images' if real else 'SYNTHETIC test images - NOT paper results'}**, {len(imgs)} 8-bit images of {imgs[0][1].shape[0]}×{imgs[0][1].shape[1]} for statistics, "
          f"{len(aimgs)} images for the attack tests. Scheme: tiled AES-256-GCM, T={TILE}, image-dependent key, chaos stage on. Values are mean ± std over images.", "",
          "## 1. Image-quality metrics (MSE, PSNR, SSIM)", "",
          "| Comparison | MSE | PSNR (dB) | SSIM |", "|---|---|---|---|",
          f"| Plain vs cipher image (proposed) | {fmt(col('mse_cipher'), 1)} | {fmt_psnr(col('psnr_cipher'))} | {fmt(col('ssim_cipher'))} |",
          f"| Plain vs cipher image (AES-ECB, contrast) | {fmt(col('mse_ecb'), 1)} | {fmt_psnr(col('psnr_ecb'))} | {fmt(col('ssim_ecb'))} |",
          f"| Plain vs decrypted image | {fmt(col('mse_decrypted'), 1)} | {fmt_psnr(col('psnr_decrypted'))} | {fmt(col('ssim_decrypted'))} |",
          f"| Plain vs chaos-stage decryption with a 1-bit-wrong key | {fmt(col('mse_wrongkey'), 1)} | {fmt_psnr(col('psnr_wrongkey'))} | {fmt(col('ssim_wrongkey'))} |", "",
          "A good cipher image has low PSNR and SSIM close to 0 against the plain image; the correct decryption must be bit-exact (MSE 0, PSNR infinite, SSIM 1). "
          "The full scheme refuses a wrong key outright (authentication fails), so the wrong-key row applies the chaos stage alone, as in the chaos-encryption literature.", "",
          f"Lossless recovery: {sum(col('exact'))}/{len(q)} images bit-exact.", "",
          "## 2. Entropy", "",
          "| Measure | Plain image | Cipher image | Random-bytes control |", "|---|---|---|---|",
          f"| Global Shannon entropy (bits/byte) | {fmt(col('ent_plain'))} | {fmt(col('ent_cipher'))} | {fmt(ctl_g)} (ideal 8) |",
          f"| Local Shannon entropy (30 blocks of 1936 pixels) | {fmt(col('lent_plain'))} | {fmt(col('lent_cipher'))} | {fmt(ctl_l)} |",
          f"| Share inside the commonly cited α = 0.05 interval 7.9019 < h < 7.9030 | {100*np.mean([LOCAL_ENT_LO < v < LOCAL_ENT_HI for v in col('lent_plain')]):.0f}% | {100*np.mean([LOCAL_ENT_LO < v < LOCAL_ENT_HI for v in col('lent_cipher')]):.0f}% | {100*np.mean([LOCAL_ENT_LO < v < LOCAL_ENT_HI for v in ctl_l]):.0f}% |", "",
          "The control is the same number of 256×256 images of truly random bytes, run through the same procedure. "
          "The interval is quoted from Wu et al. (2013) and was not re-derived here; with our block sampling even ideal random bytes fall inside it only some of the time, "
          "so judge the cipher against the control column, not against 95%. A cipher whose local entropy and pass share match the control is indistinguishable from random at this test.", "",
          "## 3. Histogram analysis", "",
          "Figure: `fig_histogram_analysis.png` (plain image, AES-ECB cipher and proposed cipher with their histograms).", "",
          "| Measure | Plain image | Cipher image |", "|---|---|---|",
          f"| Histogram variance (lower = flatter) | {fmt(col('histvar_plain'), 1)} | {fmt(col('histvar_cipher'), 1)} |",
          f"| Chi-square uniformity test, share of images passing at α = 0.05 | {100*np.mean([v > 0.05 for v in col('chi2_p_plain')]):.0f}% | **{100*np.mean([v > 0.05 for v in col('chi2_p_cipher')]):.0f}%** |", "",
          "## 4. Correlation of adjacent pixels", "",
          "Figure: `fig_correlation_scatter.png`.", "",
          "| Direction | Plain image | Cipher image |", "|---|---|---|"]
    for dn, dl in (("H", "Horizontal"), ("V", "Vertical"), ("D", "Diagonal")):
        md.append(f"| {dl} | {fmt(col('corr_plain_'+dn))} | {fmt(col('corr_cipher_'+dn))} |")
    md += ["", "## 5. Differential attack: NPCR and UACI", "",
           f"One random bit of one random pixel is flipped (same key and nonce), {a.trials} trials per image. "
           f"Critical values at α = 0.05 for {mn} pixels (Wu, Noonan, Agaian 2011): NPCR ≥ {ncrit:.4f}%, UACI in [{ulo:.4f}%, {uhi:.4f}%].", "",
           "| Measure | Mean ± std | Share of trials passing the critical value |", "|---|---|---|",
           f"| NPCR (%) | {allnp.mean():.4f} ± {allnp.std():.4f} | {100*np.mean(allnp >= ncrit):.1f}% |",
           f"| UACI (%) | {alluc.mean():.4f} ± {alluc.std():.4f} | {100*np.mean((alluc >= ulo) & (alluc <= uhi)):.1f}% |", "",
           "### Key and nonce sensitivity", "",
           "| Change | NPCR (%) between the two ciphertexts | UACI (%) |", "|---|---|---|",
           f"| 1 bit of the master key | {fmt([r['key_npcr'] for r in d])} | {fmt([r['key_uaci'] for r in d])} |",
           f"| 1 bit of the nonce | {fmt([r['nonce_npcr'] for r in d])} | {fmt([r['nonce_uaci'] for r in d])} |", "",
           f"Decryption with a 1-bit-wrong master key was rejected in {wk['wrong_key']}/{wk['n']} images (no image data released); "
           f"a 1-bit change in the header was rejected in {wk['wrong_nonce_header']}/{wk['n']}.", "",
           "## 6. Key space and brute force", "",
           "| Quantity | Value |", "|---|---|",
           "| Master key | 256 bits, key space 2^256 ≈ 1.16e77 |",
           f"| Exhaustive search at 1e12 keys/s | about {2**256/1e12/secs_per_year:.2e} years |",
           "| GCM tag | 128 bits: chance of forging one tile tag by guessing is 2^-128 |",
           "| Per-session key | derived from (K, nonce, image hash) with HKDF-SHA256, so every image and session uses a different key |", "",
           "## 7. Cryptanalysis attacks", "",
           "### 7.1 Ciphertext-only attack", "",
           "The attacker sees only the encrypted tiles. Sections 2-4 are the statistical attacks (entropy, histogram, correlation); "
           "section 6 is brute force. The cipher image is statistically indistinguishable from random bytes at the tested level.", "",
           "### 7.2 Chosen-plaintext attack with degenerate images", "",
           "Each input is encrypted under 30 random nonces. A random source fails the chi-square test (p < 0.05) in about 5% of runs.", "",
           "| Chosen input | Mean cipher entropy | Chi-square failures (p < 0.05) | Mean cipher corr H | Mean cipher corr V |", "|---|---|---|---|---|"]
    for r in cp:
        md.append(f"| {r['input']} | {r['entropy']:.4f} | {r['chi2_fail_pct']:.1f}% | {r['corr_H']:.4f} | {r['corr_V']:.4f} |")
    md += ["", "### 7.3 Known-plaintext attack when key and nonce are (wrongly) reused", "",
           "The attacker knows one pair (P1, C1), forms the keystream K = C1 xor P1, and applies it to a second ciphertext C2 made with the same key and nonce. "
           "Share of the second image recovered:", "",
           "| Design | Share of image recovered |", "|---|---|"]
    for k, v in ks.items():
        md.append(f"| {k} | {fmt(v, 2)} % |")
    md += ["", "Plain CTR-style encryption leaks the whole second image under nonce reuse. The proposed scheme derives the key from the image hash, so a different image gets a different keystream "
           "and the attacker recovers only what chance gives (about 0.4%). Fresh nonces remain mandatory; this is an extra margin, not a replacement.", "",
           "### 7.4 Chosen-ciphertext, tampering and forgery attacks", "",
           f"{len(aimgs)} images, one attack of each kind per image.", "",
           "| Attack | Detected | Exactly located |", "|---|---|---|"]
    for k, v in tam.items():
        md.append(f"| {k} | {v['detected']}/{v['n']} | {v['located']}/{v['n']} |")
    md += ["", f"**Replay of an earlier valid package:** accepted in {replay['accepted']}/{replay['n']} cases. The scheme does not prevent replay by itself; "
           "the receiver must track nonces or sequence numbers. This is a stated limitation.", "",
           "### 7.5 Noise attack and data-cut (occlusion) attack", "",
           f"Salt-and-pepper noise on ciphertext bytes and a contiguous block of ciphertext erased. Preview mode (no parity) and exact recovery with FEC "
           f"(m = {', '.join(map(str, ms_list))} parity tiles). 'Silently wrong' counts decrypted pixels that are wrong but not flagged and must be 0.", "",
           "| Attack | Level | Pixels verified (%) | PSNR of preview (dB) | SSIM of preview | Silently wrong (%) | " + " | ".join(f"Exact with m={m} (%)" for m in ms_list) + " |",
           "|---|---|---|---|---|---|" + "---|" * len(ms_list)]
    for (kind, lvl), r in nc.items():
        label = "salt-and-pepper noise" if kind == "noise" else "data cut"
        lv = f"{lvl:g} of bytes" if kind == "noise" else f"{lvl:g} of ciphertext"
        md.append(f"| {label} | {lv} | {fmt(r['verified'], 1)} | {fmt_psnr(r['psnr'])} | {fmt(r['ssim'], 3)} | {fmt(r['silent_wrong'], 3)} | " +
                  " | ".join(fmt(r[f"exact_m{m}"], 1) for m in ms_list) + " |")
    md += ["", "Preview-mode PSNR is measured with failed tiles zero-filled and flagged. The scheme never estimates missing tiles, "
           "so a classical noise-robust (approximate-decryption) cipher can show a higher PSNR here but returns wrong pixels without warning, which is unsafe for diagnosis.", "",
           f"Run time: {time.time() - t0:.0f} s."]
    with open(os.path.join(a.out, "attacks_report.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(a.out, "attacks_results.json"), "w") as f:
        json.dump({"n_images": len(imgs), "real_data": real, "quality_rows": q,
                   "tamper": tam, "replay": replay, "keystream_reuse": ks,
                   "noise_cut": {f"{k[0]}_{k[1]}": v for k, v in nc.items()}}, f, indent=1, default=float)
    print("wrote", os.path.join(a.out, "attacks_report.md"))


if __name__ == "__main__":
    main()
