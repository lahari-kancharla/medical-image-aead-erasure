"""
baselines.py - Baseline and ablation ciphers, all implemented here so that every method is
evaluated on the same data, same machine, same metrics (no copying numbers from papers).

Every function returns the ciphertext as a 1-D uint8 array (tag/padding removed) with the
same length as the plaintext byte stream, so metrics are directly comparable.

All variants take the SAME (master_key, nonce). That is the standard differential-attack
set-up used for NPCR/UACI: an attacker who can encrypt two images that differ in one pixel
under the same key/nonce and compares the ciphertexts.
"""
import hashlib
import hmac
import json
import struct

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import chaos_aes as ca


def _fixed_key(master):
    return hashlib.sha256(b"baseline/aes-key" + master).digest()


def _pad16(data):
    pad = (-len(data)) % 16
    return np.concatenate([data, np.zeros(pad, dtype=np.uint8)]) if pad else data


def aes_ecb(arr, master, nonce):
    data = ca._to_bytes(np.ascontiguousarray(arr))
    enc = Cipher(algorithms.AES(_fixed_key(master)), modes.ECB()).encryptor()
    return np.frombuffer(enc.update(_pad16(data).tobytes()) + enc.finalize(), dtype=np.uint8)[:len(data)]


def aes_cbc(arr, master, nonce):
    data = ca._to_bytes(np.ascontiguousarray(arr))
    iv = hashlib.sha256(nonce).digest()[:16]
    enc = Cipher(algorithms.AES(_fixed_key(master)), modes.CBC(iv)).encryptor()
    return np.frombuffer(enc.update(_pad16(data).tobytes()) + enc.finalize(), dtype=np.uint8)[:len(data)]


def aes_gcm(arr, master, nonce):
    data = ca._to_bytes(np.ascontiguousarray(arr))
    ct = AESGCM(_fixed_key(master)).encrypt(nonce[:12], data.tobytes(), None)
    return np.frombuffer(ct[:-ca.TAG_LEN], dtype=np.uint8)


def chaos_variant(arr, master, nonce, *, permute=True, diffuse=("sine",), aes=True, image_key=True):
    """Generic chaos(+AES) pipeline used for ablations.
    permute  : Logistic-map permutation on/off
    diffuse  : 'sine' | 'logistic' | None  (diffusion keystream map)
    aes      : AES-256-GCM layer on/off
    image_key: True -> session key derived from SHA-256(image); False -> key independent of image
    """
    arr = np.ascontiguousarray(arr)
    data = ca._to_bytes(arr)
    H = ca.image_hash(arr) if image_key else None
    aes_key, seeds, iv = ca.derive_session(master, nonce, H)
    diffuse_kind = diffuse[0] if diffuse else None
    x = ca.chaos_forward(data, seeds, permute=permute, diffuse_kind=diffuse_kind)
    if aes:
        x = np.frombuffer(AESGCM(aes_key).encrypt(iv, x.tobytes(), None)[:-ca.TAG_LEN], dtype=np.uint8)
    return x


def tiled_variant(arr, master, nonce, tile=32, image_key=True, shuffle=True, chaos=True):
    pkg = ca.encrypt_tiled(arr, master, tile=tile, nonce=nonce, shuffle=shuffle, image_key=image_key, chaos=chaos)
    return ca.tiled_ciphertext_bytes(pkg, master)


# ------------------------------------------------------------------------------------------
# Closest published design, re-implemented ARCHITECTURALLY (not the authors' code):
#   Poetro, Adi, Widodo, "Block-wise Authenticated DNA-based Image Encryption with Tamper
#   Localization using HKDF-Derived Keys", J. Comput. Theories Appl. 4(1), 2026,
#   doi:10.62411/jcta.16605.
# Their design: plaintext-hash-coupled per-block chaotic seeds, encrypt-then-MAC with a
# 128-bit truncated HMAC-SHA256 per block (tag binds header, block index and size), the
# plaintext hash H sent in the clear (authenticated) header, and a fail-closed policy
# (any bad tag -> the whole image is rejected).
# Differences of this stand-in: the confidentiality core is OUR Logistic/Sine chaos stage
# (their DNA stage is not re-implemented), and key agreement is the same pre-shared key.
# It is therefore a baseline for the authentication ARCHITECTURE, not a claim about their DNA core.
# ------------------------------------------------------------------------------------------
def _poetro_keys(master, nonce):
    return (ca._hkdf(master, nonce, b"poetro/seed", 32), ca._hkdf(master, nonce, b"poetro/mac", 32))


def poetro_encrypt(arr, master, nonce, B=16):
    arr = np.ascontiguousarray(arr)
    H = ca.image_hash(arr)
    k_seed, k_mac = _poetro_keys(master, nonce)
    grid = ca._tile_grid(arr.shape, B)
    header = json.dumps({"nonce": nonce.hex(), "shape": list(arr.shape), "dtype": str(arr.dtype),
                         "B": B, "H": H.hex()}, sort_keys=True, separators=(",", ":")).encode()
    recs = []
    for i, (r0, r1, c0, c1) in enumerate(grid):
        seed = hmac.new(k_seed, H + struct.pack(">I", i), "sha256").digest()
        ct = ca.chaos_forward(ca._to_bytes(np.ascontiguousarray(arr[r0:r1, c0:c1])), seed).tobytes()
        meta = struct.pack(">IHHI", i, r1 - r0, c1 - c0, len(ct))
        tag = hmac.new(k_mac, header + meta + ct, "sha256").digest()[:ca.TAG_LEN]
        recs.append(ct + tag)
    return struct.pack(">I", len(header)) + header + b"".join(recs)


def _poetro_parse(pkg):
    (hl,) = struct.unpack(">I", pkg[:4])
    header = pkg[4:4 + hl]
    info = json.loads(header)
    grid = ca._tile_grid(tuple(info["shape"]), info["B"])
    isz = np.dtype(info["dtype"]).itemsize
    sizes = [(r1 - r0) * (c1 - c0) * isz for (r0, r1, c0, c1) in grid]
    return header, info, grid, sizes, 4 + hl


def poetro_layout(pkg):
    """[(offset, size_incl_tag, block_index)] - sequential order, as in the paper."""
    _, _, _, sizes, pos = _poetro_parse(pkg)
    out = []
    for i, s in enumerate(sizes):
        out.append((pos, s + ca.TAG_LEN, i)); pos += s + ca.TAG_LEN
    return out


def poetro_decrypt(pkg, master):
    """Returns (image, ok_mask, accepted). accepted follows the paper's fail-closed policy."""
    header, info, grid, sizes, pos = _poetro_parse(pkg)
    nonce = bytes.fromhex(info["nonce"]); H = bytes.fromhex(info["H"])
    k_seed, k_mac = _poetro_keys(master, nonce)
    dtype = np.dtype(info["dtype"])
    out = np.zeros(tuple(info["shape"]), dtype=dtype)
    ok = np.zeros(len(grid), dtype=bool)
    for i, ((r0, r1, c0, c1), s) in enumerate(zip(grid, sizes)):
        rec = pkg[pos:pos + s + ca.TAG_LEN]; pos += s + ca.TAG_LEN
        if len(rec) != s + ca.TAG_LEN:
            continue
        ct, tag = rec[:s], rec[s:]
        meta = struct.pack(">IHHI", i, r1 - r0, c1 - c0, s)
        if not hmac.compare_digest(hmac.new(k_mac, header + meta + ct, "sha256").digest()[:ca.TAG_LEN], tag):
            continue
        seed = hmac.new(k_seed, H + struct.pack(">I", i), "sha256").digest()
        d = ca.chaos_inverse(np.frombuffer(ct, dtype=np.uint8).copy(), seed)
        out[r0:r1, c0:c1] = np.frombuffer(d.tobytes(), dtype=dtype.newbyteorder("<")).reshape(r1 - r0, c1 - c0).astype(dtype)
        ok[i] = True
    return out, ok, bool(ok.all())


def poetro_ciphertext_bytes(pkg):
    return np.concatenate([np.frombuffer(pkg[o:o + s - ca.TAG_LEN], dtype=np.uint8) for o, s, _ in poetro_layout(pkg)])


def poetro_header_hash(pkg):
    """The plaintext hash an eavesdropper can read from the header (None if it is not exposed)."""
    return bytes.fromhex(_poetro_parse(pkg)[1]["H"]) if b'"H":' in pkg[4:4 + struct.unpack(">I", pkg[:4])[0]] else None


VARIANTS = {
    # --- standard AES baselines (fixed key, as in most image-encryption comparisons)
    "AES-ECB": aes_ecb,
    "AES-CBC": aes_cbc,
    "AES-GCM": aes_gcm,
    # --- chaos-only baselines
    "Logistic-only chaos (fixed key)": lambda a, m, n: chaos_variant(a, m, n, permute=True, diffuse=("logistic",), aes=False, image_key=False),
    "Dual chaos (fixed key)": lambda a, m, n: chaos_variant(a, m, n, aes=False, image_key=False),
    "Dual chaos + SHA-256 key (no AES)": lambda a, m, n: chaos_variant(a, m, n, aes=False, image_key=True),
    # --- ablations of the proposed scheme (remove one component at a time)
    "Hybrid w/o SHA-256 image key": lambda a, m, n: chaos_variant(a, m, n, image_key=False),
    "Hybrid w/o Sine diffusion": lambda a, m, n: chaos_variant(a, m, n, diffuse=None),
    "Hybrid w/o Logistic permutation": lambda a, m, n: chaos_variant(a, m, n, permute=False),
    # --- proposed
    "Proposed-M (monolithic hybrid)": lambda a, m, n: chaos_variant(a, m, n),
    "Tiled w/o SHA-256 image key (T=32)": lambda a, m, n: tiled_variant(a, m, n, image_key=False),
    "Proposed-T (tiled hybrid, T=32)": lambda a, m, n: tiled_variant(a, m, n),
    # --- closest-prior-work style baselines for the tiled setting
    "Tiled AES-GCM, no chaos (T=32)": lambda a, m, n: tiled_variant(a, m, n, chaos=False),
    "Block-wise EtM-HMAC, Poetro-style (B=16)": lambda a, m, n: poetro_ciphertext_bytes(poetro_encrypt(a, m, n)),
}
PROPOSED = "Proposed-M (monolithic hybrid)"
PROPOSED_TILED = "Proposed-T (tiled hybrid, T=32)"
