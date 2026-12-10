"""metrics.py - standard image-encryption security metrics (operate on uint8 byte arrays)."""
import numpy as np
from scipy import stats


def entropy(b):
    counts = np.bincount(np.asarray(b).ravel(), minlength=256).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def chi_square(b):
    """Chi-square uniformity test of the byte histogram. Returns (statistic, p_value)."""
    counts = np.bincount(np.asarray(b).ravel(), minlength=256).astype(np.float64)
    exp = counts.sum() / 256.0
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    return chi2, float(stats.chi2.sf(chi2, 255))


def adjacent_correlation(img2d):
    """Correlation of horizontally / vertically / diagonally adjacent pixels (all pairs)."""
    a = np.asarray(img2d, dtype=np.float64)

    def corr(x, y):
        x, y = x.ravel(), y.ravel()
        if x.std() == 0 or y.std() == 0:
            return float("nan")           # constant image: correlation undefined
        return float(np.corrcoef(x, y)[0, 1])

    return {"H": corr(a[:, :-1], a[:, 1:]),
            "V": corr(a[:-1, :], a[1:, :]),
            "D": corr(a[:-1, :-1], a[1:, 1:])}


def npcr_uaci(c1, c2):
    c1 = np.asarray(c1, dtype=np.int16).ravel()
    c2 = np.asarray(c2, dtype=np.int16).ravel()
    npcr = 100.0 * float((c1 != c2).mean())
    uaci = 100.0 * float((np.abs(c1 - c2) / 255.0).mean())
    return npcr, uaci


def as_2d(cipher_bytes, shape):
    """Arrange cipher bytes like the source image (16-bit images -> 2 byte columns per pixel)."""
    rows = shape[0]
    return np.asarray(cipher_bytes).reshape(rows, -1)


def plaintext_view(arr):
    """Byte-level 2-D view of a plaintext image so original/cipher metrics are comparable."""
    arr = np.ascontiguousarray(arr)
    b = np.frombuffer(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(), dtype=np.uint8)
    return b.reshape(arr.shape[0], -1)
