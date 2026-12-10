"""run_tests.py - correctness tests. Run: python run_tests.py"""
import math

import numpy as np

import chaos_aes as ca
import baselines as bl

K = bytes(range(32))
rng = np.random.default_rng(0)
passed = 0


def check(name, cond):
    global passed
    print(("PASS  " if cond else "FAIL  ") + name)
    assert cond, name
    passed += 1


# 1. platform-independent sin
err = max(abs(ca.sin_pi(float(x)) - math.sin(math.pi * float(x))) for x in np.linspace(0, 1, 5001))
check(f"sin_pi matches libm (max err {err:.1e})", err < 1e-14)

# 2. lossless round trips: 8-bit, 16-bit, odd sizes, non-square, degenerate
for label, arr in [
    ("8-bit random 64x64", rng.integers(0, 256, (64, 64), dtype=np.uint8)),
    ("8-bit non-square 37x91", rng.integers(0, 256, (37, 91), dtype=np.uint8)),
    ("16-bit 12-bit range 50x70", rng.integers(0, 4096, (50, 70)).astype(np.uint16)),
    ("16-bit full range", rng.integers(0, 65536, (32, 32)).astype(np.uint16)),
    ("all black", np.zeros((40, 40), np.uint8)),
    ("all white", np.full((40, 40), 255, np.uint8)),
    ("tiny 2x2", np.array([[1, 2], [3, 4]], np.uint8)),
]:
    out, _ = ca.decrypt(ca.encrypt(arr, K), K)
    check(f"lossless: {label}", np.array_equal(out, arr) and out.dtype == arr.dtype and out.shape == arr.shape)

# 3. metadata round trip
arr = rng.integers(0, 256, (32, 32), dtype=np.uint8)
meta = b"PatientID=ANON-001;Modality=CR"
out, m = ca.decrypt(ca.encrypt(arr, K, metadata=meta), K)
check("metadata round trip", m == meta and np.array_equal(out, arr))

# 4. tamper / wrong key rejection (every region of the package)
pkg = ca.encrypt(arr, K)
hlen = int.from_bytes(pkg[:4], "big")
regions = {"header": 4 + 3, "encrypted hash": 4 + hlen + 5, "payload": len(pkg) - 40, "tag": len(pkg) - 3}
for name, pos in regions.items():
    t = bytearray(pkg); t[pos] ^= 0x01
    try:
        ca.decrypt(bytes(t), K); ok = False
    except ca.AuthenticationError:
        ok = True
    check(f"tamper rejected: {name}", ok)
wk = bytearray(K); wk[31] ^= 1
try:
    ca.decrypt(pkg, bytes(wk)); ok = False
except ca.AuthenticationError:
    ok = True
check("wrong key (1 bit) rejected", ok)

# 5. nonce handling
p1, p2 = ca.encrypt(arr, K), ca.encrypt(arr, K)
check("fresh random nonce -> different packages", p1 != p2)
n = bytes(16)
check("fixed nonce -> deterministic package", ca.encrypt(arr, K, nonce=n) == ca.encrypt(arr, K, nonce=n))

# 6. image dependence: one pixel changes the whole key stream
a2 = arr.copy(); a2[5, 5] ^= 1
c1, c2 = ca.ciphertext_bytes(ca.encrypt(arr, K, nonce=n)), ca.ciphertext_bytes(ca.encrypt(a2, K, nonce=n))
frac = float((c1 != c2).mean())
check(f"1-pixel change flips {100 * frac:.1f}% of ciphertext bytes (same key+nonce)", frac > 0.99)

# 7. baseline 'proposed' == real scheme's pre-tag ciphertext
for_arr = rng.integers(0, 256, (48, 48), dtype=np.uint8)
check("ablation 'Proposed' equals the real encrypt() ciphertext",
      np.array_equal(bl.VARIANTS[bl.PROPOSED](for_arr, K, n), ca.ciphertext_bytes(ca.encrypt(for_arr, K, nonce=n))))

# 8. unsupported dtype
try:
    ca.encrypt(np.zeros((4, 4), np.float32), K); ok = False
except ValueError:
    ok = True
check("unsupported dtype rejected", ok)


# 9. ---------------- tiled mode (v2) ----------------
for label, arr, T in [
    ("tiled 8-bit 64x64 T=16", rng.integers(0, 256, (64, 64), dtype=np.uint8), 16),
    ("tiled 8-bit non-square, edge tiles 70x45 T=32", rng.integers(0, 256, (70, 45), dtype=np.uint8), 32),
    ("tiled 16-bit 50x70 T=16", rng.integers(0, 4096, (50, 70)).astype(np.uint16), 16),
    ("tiled all black 40x40 T=16", np.zeros((40, 40), np.uint8), 16),
    ("tiled tile larger than image", rng.integers(0, 256, (10, 12), dtype=np.uint8), 64),
]:
    out, ok, _ = ca.decrypt_tiled(ca.encrypt_tiled(arr, K, tile=T), K)
    check(f"lossless: {label}", bool(ok.all()) and np.array_equal(out, arr) and out.dtype == arr.dtype)

arr = rng.integers(0, 256, (64, 64), dtype=np.uint8)
n16 = bytes(16)
pt = ca.encrypt_tiled(arr, K, tile=16, nonce=n16, metadata=b"meta")
lay = ca.tiled_layout(pt, K)
_, _, m = ca.decrypt_tiled(pt, K)
check("tiled metadata round trip", m == b"meta")

# a flipped bit in one tile is localised to exactly that tile; every other tile is still exact
b = bytearray(pt); o, s_, ti = lay[5]; b[o + 3] ^= 1
out, ok, _ = ca.decrypt_tiled(bytes(b), K)
bad = np.where(~ok)[0].tolist()
grid = ca._tile_grid(arr.shape, 16)
exact_rest = all(np.array_equal(out[r0:r1, c0:c1], arr[r0:r1, c0:c1]) for (r0, r1, c0, c1), g in zip(grid, ok) if g)
check("tiled: bit flip localised to exactly its tile", bad == [ti] and exact_rest)

# swapping two records is detected (position is bound into the AAD)
b = bytearray(pt); (oa, sa, ta), (ob, sb, tb) = lay[0], lay[1]
ra, rb = bytes(b[oa:oa + sa]), bytes(b[ob:ob + sb]); b[oa:oa + sa], b[ob:ob + sb] = rb, ra
_, ok, _ = ca.decrypt_tiled(bytes(b), K)
check("tiled: swapped records both rejected", sorted(np.where(~ok)[0].tolist()) == sorted([ta, tb]))

# erased record (zeros) is flagged, never returned as pixels
b = bytearray(pt); o, s_, ti = lay[7]; b[o:o + s_] = bytes(s_)
out, ok, _ = ca.decrypt_tiled(bytes(b), K)
check("tiled: erased record flagged", np.where(~ok)[0].tolist() == [ti])

# control block (header / encrypted hash) tampering and wrong key -> hard failure
hlen = int.from_bytes(pt[:4], "big")
for name, pos in {"header": 4 + 3, "encrypted hash": 4 + hlen + 5}.items():
    t = bytearray(pt); t[pos] ^= 1
    try:
        ca.decrypt_tiled(bytes(t), K); ok_ = False
    except ca.AuthenticationError:
        ok_ = True
    check(f"tiled: {name} tamper rejected", ok_)
try:
    ca.decrypt_tiled(pt, bytes(wk)); ok_ = False
except ca.AuthenticationError:
    ok_ = True
check("tiled: wrong key rejected", ok_)

# truncated package: missing tiles are flagged, not crashed
out, ok, _ = ca.decrypt_tiled(pt[:-200], K)
check("tiled: truncated package flags missing tiles", (~ok).sum() >= 1 and ok.sum() >= 1)

# a monolithic package is not accepted as tiled
try:
    ca.decrypt_tiled(ca.encrypt(arr, K), K); ok_ = False
except ca.AuthenticationError:
    ok_ = True
check("tiled: monolithic package refused", ok_)

# chaotic interleaving: transmission order is not the raster order, and is key dependent
order1 = [x[2] for x in lay]
order2 = [x[2] for x in ca.tiled_layout(ca.encrypt_tiled(arr, K, tile=16, nonce=bytes([1]) * 16), K)]
check("tiled: order is shuffled and nonce dependent", order1 != sorted(order1) and order1 != order2)

# global avalanche through the image-dependent key: one pixel changes EVERY tile's ciphertext
a2 = arr.copy(); a2[3, 3] ^= 1
c1 = ca.tiled_ciphertext_bytes(ca.encrypt_tiled(arr, K, tile=16, nonce=n16), K)
c2 = ca.tiled_ciphertext_bytes(ca.encrypt_tiled(a2, K, tile=16, nonce=n16), K)
frac = float((c1 != c2).mean())
check(f"tiled: 1-pixel change flips {100 * frac:.1f}% of ciphertext bytes (image key)", frac > 0.99)
c3 = ca.tiled_ciphertext_bytes(ca.encrypt_tiled(arr, K, tile=16, nonce=n16, image_key=False), K)
c4 = ca.tiled_ciphertext_bytes(ca.encrypt_tiled(a2, K, tile=16, nonce=n16, image_key=False), K)
frac2 = float((c3 != c4).mean())
check(f"tiled w/o image key: change stays local ({100 * frac2:.1f}% of bytes)", frac2 < 0.1)

# tile ablation equals the real API's ciphertext
check("tiled variant in baselines == real encrypt_tiled ciphertext",
      np.array_equal(bl.VARIANTS[bl.PROPOSED_TILED](arr, K, n16),
                     ca.tiled_ciphertext_bytes(ca.encrypt_tiled(arr, K, tile=32, nonce=n16), K)))

# identical tiles (e.g. black background) must not produce identical ciphertext (no ECB leakage)
flat = np.zeros((64, 64), np.uint8)
cf = ca.tiled_ciphertext_bytes(ca.encrypt_tiled(flat, K, tile=16, nonce=n16, shuffle=False), K).reshape(16, -1)
check("tiled: 16 identical black tiles -> 16 distinct ciphertexts", len({r.tobytes() for r in cf}) == 16)

# 10. ---------------- baselines for the closest prior work ----------------
arr = rng.integers(0, 256, (64, 70), dtype=np.uint8)
pn = ca.encrypt_tiled(arr, K, tile=16, nonce=n16, chaos=False)
out, ok, _ = ca.decrypt_tiled(pn, K)
check("tiled AES-GCM without chaos: lossless", bool(ok.all()) and np.array_equal(out, arr))
check("no-chaos ciphertext differs from chaos ciphertext",
      not np.array_equal(ca.tiled_ciphertext_bytes(pn, K), ca.tiled_ciphertext_bytes(ca.encrypt_tiled(arr, K, tile=16, nonce=n16), K)))
lay_n = ca.tiled_layout(pn, K); b = bytearray(pn); o, s_, ti = lay_n[4]; b[o + 2] ^= 1
_, ok, _ = ca.decrypt_tiled(bytes(b), K)
check("no-chaos tiled: bit flip localised to exactly its tile", np.where(~ok)[0].tolist() == [ti])

pp = bl.poetro_encrypt(arr, K, n16)
out, ok, acc = bl.poetro_decrypt(pp, K)
check("Poetro-style baseline: lossless round trip", acc and np.array_equal(out, arr))
b = bytearray(pp); o, s_, ti = bl.poetro_layout(pp)[7]; b[o + 5] ^= 1
out, ok, acc = bl.poetro_decrypt(bytes(b), K)
check("Poetro-style baseline: flip localised, image rejected (fail-closed)", (not acc) and np.where(~ok)[0].tolist() == [ti])
a2 = arr.copy(); a2[0, 0] ^= 1
c1 = bl.poetro_ciphertext_bytes(pp); c2 = bl.poetro_ciphertext_bytes(bl.poetro_encrypt(a2, K, n16))
check("Poetro-style baseline: 1-pixel change flips >99% of ciphertext (plaintext-hash seeds)", float((c1 != c2).mean()) > 0.99)

# hash exposure: baseline publishes SHA-256(image) in its header (offline guess confirmation); ours does not
check("Poetro-style header exposes the plaintext hash", bl.poetro_header_hash(pp) == ca.image_hash(arr))
for label, pk in (("monolithic", ca.encrypt(arr, K, nonce=n16)), ("tiled", ca.encrypt_tiled(arr, K, tile=16, nonce=n16))):
    check(f"ours ({label}): plaintext hash is not readable from the package", ca.image_hash(arr) not in pk
          and ca.image_hash(arr).hex().encode() not in pk)

# 11. ---------------- FEC (Reed-Solomon erasure code over tile records) ----------------
arr = rng.integers(0, 256, (64, 64), dtype=np.uint8)
pf = ca.encrypt_tiled(arr, K, tile=16, nonce=n16, fec=4)            # 16 tiles + 4 parity
lay = ca.tiled_layout(pf, K)
out, ok, _ = ca.decrypt_tiled(pf, K)
check("fec: lossless without damage", bool(ok.all()) and np.array_equal(out, arr))
check("fec overhead = parity records only", len(pf) - len(ca.encrypt_tiled(arr, K, tile=16, nonce=n16)) == 4 * (lay[0][1] + 16))

def erase(pkg, lay, which):
    b = bytearray(pkg)
    for w in which:
        o, s_, _t = lay[w]; b[o:o + s_] = bytes(s_)
    return bytes(b)

rep = {}
out, ok, _ = ca.decrypt_tiled(erase(pf, lay, [0, 3, 7, 12]), K, report=rep)
check("fec: any 4 erased tiles repaired bit-exactly", bool(ok.all()) and np.array_equal(out, arr) and int(rep["failed_before_fec"].sum()) == 4)
out, ok, _ = ca.decrypt_tiled(erase(pf, lay, [0, 3, 7, 12, 13]), K)
check("fec: 5 erasures > 4 parity -> not repaired, flagged, nothing wrong returned", int((~ok).sum()) == 5)
grid = ca._tile_grid(arr.shape, 16)
check("fec: unrepaired case keeps good tiles exact",
      all(np.array_equal(out[r0:r1, c0:c1], arr[r0:r1, c0:c1]) for (r0, r1, c0, c1), g in zip(grid, ok) if g))

# damaged parity records are detected and not used
b = bytearray(pf); b[len(pf) - 5] ^= 1; b[len(pf) - (lay[0][1] + 16) - 5] ^= 1          # corrupt 2 of 4 parity records
b = bytearray(erase(bytes(b), lay, [2, 9]))
out, ok, _ = ca.decrypt_tiled(bytes(b), K)
check("fec: 2 lost tiles + 2 corrupted parity records -> still repaired", bool(ok.all()) and np.array_equal(out, arr))
b = bytearray(pf); b[len(pf) - 5] ^= 1; b[len(pf) - (lay[0][1] + 16) - 5] ^= 1
out, ok, _ = ca.decrypt_tiled(erase(bytes(b), lay, [2, 9, 11]), K)
check("fec: corrupted parity is never used (3 lost, 2 good parity -> not repaired)", int((~ok).sum()) == 3)

# tampering that FEC repairs stays visible in the report
b = bytearray(pf); o, s_, ti = lay[5]; b[o + 4] ^= 1
rep = {}
out, ok, _ = ca.decrypt_tiled(bytes(b), K, report=rep)
check("fec: tampered tile repaired from authentic parity, tamper still reported", bool(ok.all()) and np.array_equal(out, arr) and np.where(rep["failed_before_fec"])[0].tolist() == [ti])

# unequal record sizes (edge tiles) and 16-bit data
for label, a2, T in [("edge tiles 70x45 T=32", rng.integers(0, 256, (70, 45), dtype=np.uint8), 32),
                     ("16-bit 50x70 T=16", rng.integers(0, 4096, (50, 70)).astype(np.uint16), 16)]:
    p2 = ca.encrypt_tiled(a2, K, tile=T, nonce=n16, fec=3); l2 = ca.tiled_layout(p2, K)
    out, ok, _ = ca.decrypt_tiled(erase(p2, l2, [0, 2, len(l2) - 1]), K)
    check(f"fec: repair with unequal records ({label})", bool(ok.all()) and np.array_equal(out, a2))
try:
    ca.encrypt_tiled(np.zeros((64, 64), np.uint8), K, tile=4, fec=1); ok_ = False   # 256 tiles + 1 > 256
except ValueError:
    ok_ = True
check("fec: tiles + parity > 256 rejected", ok_)

print(f"\nAll {passed} checks passed.")
