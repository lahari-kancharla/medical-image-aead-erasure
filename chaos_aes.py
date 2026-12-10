"""
chaos_aes.py - Hybrid Chaos-AES image encryption scheme (core implementation).

Pipeline (encryption):
    1. H          = SHA-256(shape || dtype || raw pixel bytes)          image-dependent value
    2. session    = HKDF-SHA256(master_key, salt=nonce, info=label||H)  -> AES key, chaos seeds, GCM IV
    3. permute    : pixel BYTES are shuffled by the Logistic-map ordering        (confusion)
    4. diffuse    : XOR with Sine-map keystream + forward XOR chaining           (diffusion)
    5. AES-256-GCM: encrypts the chaos-scrambled bytes (confidentiality + integrity)
    6. H itself is sent AES-GCM-encrypted under a key derived from (master_key, nonce),
       so the receiver, who does not have the image yet, can recompute the session key.

Everything operates on raw bytes, so recovery is bit-exact for any bit depth
(8-bit PNG/JPEG decodes, 16-bit DICOM pixel data, ...).

Cross-machine determinism: the Logistic map uses only * and -, and the Sine map uses a
fixed-order polynomial for sin(pi*x) (only * and +), so every step is plain IEEE-754
double arithmetic and gives identical sequences on sender and receiver machines.
(libm's sin() is NOT guaranteed bit-identical across platforms, and chaos amplifies
last-bit differences.)
"""
import functools
import hashlib
import json
import os
import struct

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

NONCE_LEN = 16
VERSION = 1
TAG_LEN = 16
SUPPORTED_DTYPES = ("uint8", "uint16")


class AuthenticationError(Exception):
    """Raised when GCM authentication or the end-to-end SHA-256 check fails."""


# --------------------------------------------------------------------------------------
# Deterministic chaotic maps
# --------------------------------------------------------------------------------------
_PI = 3.141592653589793
_SIN_DIVISORS = [float((2 * k) * (2 * k + 1)) for k in range(10, 0, -1)]  # 420, 342, ..., 6


def sin_pi(x):
    """sin(pi*x) for x in [0, 1] using only IEEE +,-,*,/ (platform independent)."""
    t = x if x <= 0.5 else 1.0 - x          # sin(pi x) = sin(pi (1-x))
    z = _PI * t
    z2 = z * z
    p = 1.0
    for d in _SIN_DIVISORS:                  # Horner form of the Taylor series up to z^21
        p = 1.0 - (z2 / d) * p
    return z * p


def logistic_sequence(x0, r, n, burn=1000):
    """x_{k+1} = r * x_k * (1 - x_k)"""
    x = x0
    for _ in range(burn):
        x = r * x * (1.0 - x)
    out = [0.0] * n
    for i in range(n):
        x = r * x * (1.0 - x)
        out[i] = x
    return np.asarray(out, dtype=np.float64)


def sine_sequence(y0, r, n, burn=1000):
    """y_{k+1} = r * sin(pi * y_k)"""
    y = y0
    for _ in range(burn):
        y = r * sin_pi(y)
    out = [0.0] * n
    for i in range(n):
        y = r * sin_pi(y)
        out[i] = y
    return np.asarray(out, dtype=np.float64)


_MAPS = {"logistic": (logistic_sequence, 3.90, 3.99), "sine": (sine_sequence, 0.96, 0.999)}


def _unit(b):
    """8 bytes -> float in [0, 1)."""
    return int.from_bytes(b, "big") / 2.0 ** (8 * len(b))


def _looks_chaotic(seq_fn, x0, r):
    """Cheap guard against periodic windows: a chaotic orbit does not revisit values."""
    s = seq_fn(x0, r, 300, burn=500)
    return len(set(np.round(s, 6).tolist())) >= 295


@functools.lru_cache(maxsize=8192)
def derive_map_params(label, seeds, kind):
    """Deterministically turn 32 seed bytes into (x0, r) that are verified chaotic."""
    seq_fn, r_lo, r_hi = _MAPS[kind]
    ctr = 0
    while True:
        d = hashlib.sha256(label + seeds + struct.pack(">I", ctr)).digest()
        x0 = 0.1 + 0.8 * _unit(d[:8])
        r = r_lo + (r_hi - r_lo) * _unit(d[8:16])
        if _looks_chaotic(seq_fn, x0, r):
            return x0, r
        ctr += 1


def _permutation(seeds, n, kind="logistic"):
    x0, r = derive_map_params(b"perm", seeds, kind)
    seq = _MAPS[kind][0](x0, r, n)
    return np.argsort(seq, kind="stable")


def _keystream(seeds, n, kind="sine"):
    """n pseudo-random bytes; 4 bytes are harvested from every chaotic iterate."""
    x0, r = derive_map_params(b"diff", seeds, kind)
    m = (n + 3) // 4
    seq = _MAPS[kind][0](x0, r, m)
    u = (seq * float(1 << 48)).astype(np.uint64)
    ks = np.empty(4 * m, dtype=np.uint8)
    for j in range(4):
        ks[j::4] = ((u >> np.uint64(8 + 8 * j)) & np.uint64(255)).astype(np.uint8)
    return ks[:n]


def chaos_forward(data, seeds, permute=True, diffuse_kind="sine"):
    """data: 1-D uint8 array. Returns scrambled uint8 array of the same length."""
    x = data
    if permute:
        x = x[_permutation(seeds, len(x))]
    if diffuse_kind:
        t = x ^ _keystream(seeds, len(x), diffuse_kind)
        x = np.bitwise_xor.accumulate(t)          # forward diffusion: change spreads to the end
    return x


def chaos_inverse(cipher, seeds, permute=True, diffuse_kind="sine"):
    x = cipher
    if diffuse_kind:
        t = x.copy()
        t[1:] ^= x[:-1]                            # undo the XOR chaining
        x = t ^ _keystream(seeds, len(x), diffuse_kind)
    if permute:
        perm = _permutation(seeds, len(x))
        out = np.empty_like(x)
        out[perm] = x
        x = out
    return x


# --------------------------------------------------------------------------------------
# Key management
# --------------------------------------------------------------------------------------
def image_hash(arr):
    h = hashlib.sha256()
    h.update(str(tuple(arr.shape)).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    return h.digest()


def _hkdf(master, nonce, info, length):
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=nonce, info=info).derive(master)


def derive_session(master, nonce, H=None):
    """Returns (aes_key[32], chaos_seeds[32], gcm_iv[12]). H=None -> image-independent key."""
    info = b"mcae/session/v1" + (H if H is not None else b"")
    m = _hkdf(master, nonce, info, 76)
    return m[:32], m[32:64], m[64:76]


def derive_aux(master, nonce, label):
    """Keys for protecting the transmitted image hash (label=b'hash') or DICOM metadata (b'meta')."""
    m = _hkdf(master, nonce, b"mcae/" + label + b"/v1", 44)
    return m[:32], m[32:44]


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def _check_arr(arr):
    arr = np.asarray(arr)
    if str(arr.dtype) not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {arr.dtype}")
    return np.ascontiguousarray(arr)


def _to_bytes(arr):
    return np.frombuffer(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(), dtype=np.uint8)


def encrypt(arr, master_key, nonce=None, metadata=b""):
    """Encrypt an image array. Returns a self-contained package (bytes)."""
    arr = _check_arr(arr)
    if len(master_key) < 16:
        raise ValueError("master_key must be at least 16 bytes")
    nonce = os.urandom(NONCE_LEN) if nonce is None else nonce
    if len(nonce) != NONCE_LEN:
        raise ValueError(f"nonce must be {NONCE_LEN} bytes")

    H = image_hash(arr)
    aes_key, seeds, iv = derive_session(master_key, nonce, H)
    meta_len = len(metadata) + TAG_LEN if metadata else 0
    header = json.dumps(
        {"v": VERSION, "nonce": nonce.hex(), "shape": list(arr.shape),
         "dtype": str(arr.dtype), "meta_len": meta_len},
        sort_keys=True, separators=(",", ":")).encode()

    hk, hiv = derive_aux(master_key, nonce, b"hash")
    enc_h = AESGCM(hk).encrypt(hiv, H, header)                 # 32 + 16 bytes
    meta_ct = b""
    if metadata:
        mk, miv = derive_aux(master_key, nonce, b"meta")
        meta_ct = AESGCM(mk).encrypt(miv, metadata, header)

    scrambled = chaos_forward(_to_bytes(arr), seeds)
    payload = AESGCM(aes_key).encrypt(iv, scrambled.tobytes(), header)   # ciphertext || tag
    return struct.pack(">I", len(header)) + header + enc_h + meta_ct + payload


def parse_package(package):
    (hlen,) = struct.unpack(">I", package[:4])
    header = package[4:4 + hlen]
    info = json.loads(header)
    pos = 4 + hlen
    enc_h = package[pos:pos + 48]; pos += 48
    meta_ct = package[pos:pos + info["meta_len"]]; pos += info["meta_len"]
    payload = package[pos:]
    return header, info, enc_h, meta_ct, payload


def decrypt(package, master_key):
    """Returns (image_array, metadata_bytes). Raises AuthenticationError on any tampering/wrong key."""
    try:
        header, info, enc_h, meta_ct, payload = parse_package(package)
        nonce = bytes.fromhex(info["nonce"])
        hk, hiv = derive_aux(master_key, nonce, b"hash")
        H = AESGCM(hk).decrypt(hiv, enc_h, header)
        aes_key, seeds, iv = derive_session(master_key, nonce, H)
        scrambled = np.frombuffer(AESGCM(aes_key).decrypt(iv, payload, header), dtype=np.uint8).copy()
        metadata = b""
        if meta_ct:
            mk, miv = derive_aux(master_key, nonce, b"meta")
            metadata = AESGCM(mk).decrypt(miv, meta_ct, header)
    except (InvalidTag, ValueError, KeyError, struct.error, json.JSONDecodeError) as e:
        raise AuthenticationError(f"authentication failed: {type(e).__name__}") from e

    data = chaos_inverse(scrambled, seeds)
    dtype = np.dtype(info["dtype"]).newbyteorder("<")
    arr = np.frombuffer(data.tobytes(), dtype=dtype).reshape(info["shape"]).astype(info["dtype"])
    if image_hash(arr) != H:                                    # end-to-end integrity / lossless check
        raise AuthenticationError("SHA-256 of decrypted image does not match transmitted hash")
    return arr, metadata


def ciphertext_bytes(package):
    """The AES-GCM ciphertext bytes (tag removed) - this is what an eavesdropper sees as 'the image'."""
    return np.frombuffer(parse_package(package)[4][:-TAG_LEN], dtype=np.uint8)


# --------------------------------------------------------------------------------------
# Tiled mode (package v2): every tile is chaos-scrambled and sealed with its own AES-GCM tag.
#   * a damaged / modified / swapped tile is detected AND localised (tag + position-bound AAD)
#   * intact tiles are still recovered bit-exactly (loss resilience)
#   * tiles are transmitted in a chaotic (key-dependent) order, so a burst of lost packets
#     becomes scattered tiles instead of one large missing region
#   * the image-dependent key (SHA-256 of the whole image) makes EVERY tile's ciphertext
#     change when one pixel changes, which restores global avalanche across tiles
# Assumption: tile records are delivered with their position known (packet framing); a lost
# record is an erasure, not a deletion that shifts later records.
# --------------------------------------------------------------------------------------
VERSION_TILED = 2


# --------------------------------------------------------------------------------------
# Erasure code (FEC) over tile records: systematic Cauchy Reed-Solomon over GF(2^8).
# k data shards (the n tile records, in transmission order) + m parity shards: ANY m erasures
# are recovered bit-exactly. Authentication turns damaged tiles into erasures (their positions
# are known because the GCM tag fails), which is the ideal case for an erasure code.
# --------------------------------------------------------------------------------------
_EXP = np.zeros(512, dtype=np.int64)
_LOG = np.zeros(256, dtype=np.int64)
_x = 1
for _i in range(255):
    _EXP[_i] = _x; _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]
_a, _b = np.arange(256)[:, None], np.arange(256)[None, :]
_MUL = _EXP[_LOG[_a] + _LOG[_b]].astype(np.uint8)
_MUL[0, :] = 0; _MUL[:, 0] = 0
del _x, _i, _a, _b


def _gf_inv(a):
    return int(_EXP[255 - _LOG[a]])


def _cauchy(k, m):
    if k + m > 256:
        raise ValueError("FEC needs tiles + parity <= 256")
    return [[_gf_inv((k + j) ^ i) for i in range(k)] for j in range(m)]


def fec_encode(shards, m):
    """shards: list of equal-length uint8 arrays -> list of m parity arrays."""
    k = len(shards)
    C = _cauchy(k, m)
    out = []
    for j in range(m):
        p = np.zeros_like(shards[0])
        for i in range(k):
            p ^= _MUL[C[j][i]][shards[i]]
        out.append(p)
    return out


def _gf_mat_inv(A):
    n = len(A)
    M = [list(map(int, row)) + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col])
        M[col], M[piv] = M[piv], M[col]
        inv = _gf_inv(M[col][col])
        M[col] = [int(_MUL[inv][v]) for v in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [a ^ int(_MUL[f][b]) for a, b in zip(M[r], M[col])]
    return [row[n:] for row in M]


def fec_decode(known, missing, parity, k, m):
    """known: {pos: shard}, missing: [pos], parity: {j: shard} (authentic ones only).
    Returns {pos: shard} for every missing position, or None if there are not enough parity shards."""
    if not missing:
        return {}
    if len(missing) > len(parity):
        return None
    C = _cauchy(k, m)
    js = sorted(parity)[:len(missing)]
    S = []
    for j in js:
        s = parity[j].copy()
        for i, d in known.items():
            s ^= _MUL[C[j][i]][d]
        S.append(s)
    Ainv = _gf_mat_inv([[C[j][u] for u in missing] for j in js])
    out = {}
    for c, u in enumerate(missing):
        d = np.zeros_like(S[0])
        for r in range(len(js)):
            d ^= _MUL[Ainv[c][r]][S[r]]
        out[u] = d
    return out


def _tile_grid(shape, tile):
    rows, cols = shape[0], shape[1]
    return [(r, min(r + tile, rows), c, min(c + tile, cols))
            for r in range(0, rows, tile) for c in range(0, cols, tile)]


def _tile_seeds(seeds, i):
    return hashlib.sha256(seeds + b"tile" + struct.pack(">I", i)).digest()


def _tile_iv(iv, i):
    """GCM deterministic IV (NIST SP 800-38D): 64-bit fixed field || 32-bit tile counter.
    The AES key is unique per image/nonce, so (key, IV) never repeats."""
    return iv[:8] + struct.pack(">I", i)


def _tile_order(seeds, n, shuffle):
    if not shuffle or n < 2:
        return np.arange(n)
    return _permutation(hashlib.sha256(seeds + b"order").digest(), n)


def _tiled_control(package, master_key):
    """Authenticate and parse the control block (header, encrypted hash, metadata)."""
    try:
        (hlen,) = struct.unpack(">I", package[:4])
        header = package[4:4 + hlen]
        info = json.loads(header)
        if info.get("v") != VERSION_TILED:
            raise ValueError("not a tiled package")
        pos = 4 + hlen
        enc_h = package[pos:pos + 48]; pos += 48
        meta_ct = package[pos:pos + info["meta_len"]]; pos += info["meta_len"]
        nonce = bytes.fromhex(info["nonce"])
        hk, hiv = derive_aux(master_key, nonce, b"hash")
        H = AESGCM(hk).decrypt(hiv, enc_h, header)
        aes_key, seeds, iv = derive_session(master_key, nonce, H if info["ik"] else None)
        metadata = b""
        if meta_ct:
            mk, miv = derive_aux(master_key, nonce, b"meta")
            metadata = AESGCM(mk).decrypt(miv, meta_ct, header)
    except (InvalidTag, ValueError, KeyError, TypeError, struct.error, json.JSONDecodeError) as e:
        raise AuthenticationError(f"control block authentication failed: {type(e).__name__}") from e
    shape = tuple(info["shape"])
    dtype = np.dtype(info["dtype"])
    grid = _tile_grid(shape, info["tile"])
    order = _tile_order(seeds, len(grid), info["shuf"])
    sizes = [(r1 - r0) * (c1 - c0) * dtype.itemsize + TAG_LEN for (r0, r1, c0, c1) in grid]
    return dict(header=header, info=info, H=H, aes_key=aes_key, seeds=seeds, iv=iv, metadata=metadata,
                shape=shape, dtype=dtype, grid=grid, order=order, sizes=sizes, body_offset=pos, fec=int(info.get("fec", 0)))


def encrypt_tiled(arr, master_key, tile=32, nonce=None, metadata=b"", shuffle=True, image_key=True, chaos=True, fec=0):
    """Tile-wise authenticated hybrid encryption. Returns a package (bytes).
    chaos=False drops the Logistic/Sine stage and leaves plain per-tile AES-256-GCM (ablation baseline).
    fec=m appends m authenticated Reed-Solomon parity records: any m damaged/lost tile records are recovered exactly."""
    arr = _check_arr(arr)
    if arr.ndim != 2:
        raise ValueError("tiled mode expects a 2-D image")
    if len(master_key) < 16:
        raise ValueError("master_key must be at least 16 bytes")
    if tile < 1:
        raise ValueError("tile must be >= 1")
    nonce = os.urandom(NONCE_LEN) if nonce is None else nonce
    if len(nonce) != NONCE_LEN:
        raise ValueError(f"nonce must be {NONCE_LEN} bytes")

    H = image_hash(arr)
    aes_key, seeds, iv = derive_session(master_key, nonce, H if image_key else None)
    grid = _tile_grid(arr.shape, tile)
    order = _tile_order(seeds, len(grid), shuffle)
    header = json.dumps(
        {"v": VERSION_TILED, "nonce": nonce.hex(), "shape": list(arr.shape), "dtype": str(arr.dtype),
         "meta_len": (len(metadata) + TAG_LEN) if metadata else 0, "tile": int(tile), "n": len(grid),
         "shuf": bool(shuffle), "ik": bool(image_key), "ch": bool(chaos), "fec": int(fec)},
        sort_keys=True, separators=(",", ":")).encode()

    hk, hiv = derive_aux(master_key, nonce, b"hash")
    enc_h = AESGCM(hk).encrypt(hiv, H, header)
    meta_ct = b""
    if metadata:
        mk, miv = derive_aux(master_key, nonce, b"meta")
        meta_ct = AESGCM(mk).encrypt(miv, metadata, header)

    aead = AESGCM(aes_key)
    records = []
    for i, (r0, r1, c0, c1) in enumerate(grid):
        data = _to_bytes(np.ascontiguousarray(arr[r0:r1, c0:c1]))
        scrambled = chaos_forward(data, _tile_seeds(seeds, i)) if chaos else data
        records.append(aead.encrypt(_tile_iv(iv, i), scrambled.tobytes(), header + struct.pack(">I", i)))
    ordered = [records[int(i)] for i in order]
    body = b"".join(ordered)
    if fec:
        if fec < 0 or len(grid) + fec > 256:
            raise ValueError("fec must satisfy 0 <= fec and tiles + fec <= 256")
        L = max(len(r) for r in ordered)
        shards = [np.frombuffer(r + bytes(L - len(r)), dtype=np.uint8).copy() for r in ordered]
        for j, p in enumerate(fec_encode(shards, fec)):
            body += aead.encrypt(_tile_iv(iv, len(grid) + j), p.tobytes(), header + struct.pack(">I", len(grid) + j))
    return struct.pack(">I", len(header)) + header + enc_h + meta_ct + body


def tiled_layout(package, master_key):
    """[(offset_in_package, size, tile_index)] in transmission order (needs the key: order is secret)."""
    c = _tiled_control(package, master_key)
    out, pos = [], c["body_offset"]
    for i in c["order"]:
        i = int(i)
        out.append((pos, c["sizes"][i], i))
        pos += c["sizes"][i]
    return out


def decrypt_tiled(package, master_key, report=None):
    """Returns (image, ok_mask, metadata).
    ok_mask[i] is True when tile i authenticated (directly or after FEC repair) and was recovered
    bit-exactly; failed tiles are zero-filled and flagged (never returned as silently wrong pixels).
    report (optional dict) receives 'failed_before_fec': mask of tiles whose own record failed authentication,
    so damage stays visible even when FEC repaired it.
    Raises AuthenticationError if the control block fails, or if every tile passed but the
    end-to-end SHA-256 does not match."""
    c = _tiled_control(package, master_key)
    grid, dtype, n = c["grid"], c["dtype"], len(c["grid"])
    out = np.zeros(c["shape"], dtype=dtype)
    ok = np.zeros(n, dtype=bool)
    aead = AESGCM(c["aes_key"])
    chaos_on = c["info"].get("ch", True)
    pos = c["body_offset"]
    recs = {}                                    # transmission position -> authentic record bytes

    def place(i, scrambled):
        r0, r1, c0, c1 = grid[i]
        data = chaos_inverse(scrambled, _tile_seeds(c["seeds"], i)) if chaos_on else scrambled
        out[r0:r1, c0:c1] = np.frombuffer(data.tobytes(), dtype=dtype.newbyteorder("<")) \
            .reshape(r1 - r0, c1 - c0).astype(dtype)
        ok[i] = True

    for p in range(n):
        i = int(c["order"][p])
        size = c["sizes"][i]
        rec = package[pos:pos + size]
        pos += size
        if len(rec) != size:
            continue
        try:
            scrambled = np.frombuffer(
                aead.decrypt(_tile_iv(c["iv"], i), rec, c["header"] + struct.pack(">I", i)),
                dtype=np.uint8).copy()
        except InvalidTag:
            continue
        recs[p] = rec
        place(i, scrambled)
    if report is not None:
        report["failed_before_fec"] = ~ok.copy()

    m = c["fec"]
    if m and not ok.all():
        L = max(c["sizes"])
        parity = {}
        for j in range(m):
            rec = package[pos:pos + L + TAG_LEN]
            pos += L + TAG_LEN
            if len(rec) != L + TAG_LEN:
                continue
            try:
                parity[j] = np.frombuffer(aead.decrypt(_tile_iv(c["iv"], n + j), rec,
                                                       c["header"] + struct.pack(">I", n + j)), dtype=np.uint8).copy()
            except InvalidTag:
                continue
        known = {p: np.frombuffer(r + bytes(L - len(r)), dtype=np.uint8).copy() for p, r in recs.items()}
        missing = [p for p in range(n) if p not in recs]
        fixed = fec_decode(known, missing, parity, n, m)
        for p, shard in (fixed or {}).items():
            i = int(c["order"][p])
            rec = shard.tobytes()[:c["sizes"][i]]
            try:
                scrambled = np.frombuffer(
                    aead.decrypt(_tile_iv(c["iv"], i), rec, c["header"] + struct.pack(">I", i)),
                    dtype=np.uint8).copy()
            except InvalidTag:
                continue
            place(i, scrambled)
    if ok.all() and image_hash(out) != c["H"]:
        raise AuthenticationError("SHA-256 of decrypted image does not match transmitted hash")
    return out, ok, c["metadata"]


def tiled_ciphertext_bytes(package, master_key):
    """Tile ciphertexts (tags removed) in transmission order - what a passive attacker sees."""
    parts = [np.frombuffer(package[o:o + s - TAG_LEN], dtype=np.uint8) for o, s, _ in tiled_layout(package, master_key)]
    return np.concatenate(parts)


# --------------------------------------------------------------------------------------
# Optional DICOM helpers (require `pip install pydicom`)
# --------------------------------------------------------------------------------------
def encrypt_dicom(path, master_key, nonce=None):
    """Encrypt pixel data; the rest of the DICOM dataset (incl. patient tags) goes into encrypted metadata."""
    import io
    import pydicom
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array
    del ds.PixelData
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds)
    return encrypt(arr, master_key, nonce=nonce, metadata=buf.getvalue())


def decrypt_dicom(package, master_key, out_path):
    import io
    import pydicom
    arr, meta = decrypt(package, master_key)
    ds = pydicom.dcmread(io.BytesIO(meta))
    ds.PixelData = arr.astype(arr.dtype.newbyteorder("<")).tobytes()
    ds.save_as(out_path)
    return arr
