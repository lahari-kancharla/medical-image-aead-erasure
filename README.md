# Loss-Tolerant Authenticated Encryption of Medical Images

Code for the paper *"Loss-Tolerant Authenticated Encryption of Medical Images with a Concealed Hash and Erasure-Coded Exact Recovery"*.
Tile-wise AES-256-GCM, image hash sent encrypted, key-dependent tile order, and authenticated Reed-Solomon parity for exact recovery of damaged tiles.

Dataset (not included): Kaggle "Chest X-Ray Images (Pneumonia)". Without `--data`, the scripts use synthetic stand-in images (code check only).

## Files
| File | Purpose |
|---|---|
| `chaos_aes.py` | The scheme. Monolithic mode (`encrypt`/`decrypt`) and tiled mode (`encrypt_tiled`/`decrypt_tiled`). SHA-256 image hash, HKDF session keys, Logistic permutation, Sine diffusion, AES-256-GCM, hash transmission, optional DICOM helpers |
| `baselines.py` | AES-ECB/CBC/GCM, chaos-only variants, ablations, **tiled AES-GCM without chaos**, and a **Poetro-style block-wise EtM-HMAC baseline** (closest prior design, re-implemented from its description) |
| `metrics.py` | Entropy, chi-square, adjacent-pixel correlation, NPCR, UACI |
| `evaluate.py` | Standard security evaluation (tables + figures) |
| `evaluate_resilience.py` | Tamper localisation, bit-error and burst-loss resilience, tile-size trade-off |
| `docs/architecture.png` | Architecture diagram for slides (source: `docs/architecture.mmd`) |
| `run_tests.py` | 58 correctness tests |

## Colab quick run
```
!unzip -q chaos_aes_project.zip && %cd chaos_aes
!pip install -q -r requirements.txt
!python run_tests.py
path = "/kaggle/input/chest-xray-pneumonia"          # after kagglehub.dataset_download(...)
!python evaluate.py --data "{path}" --n 100 --size 256 --out results
!python evaluate_resilience.py --data "{path}" --n 30 --size 256 --reps 3 --out results_resilience   # ~8-10 min on Colab
```
Without `--data` both scripts use synthetic stand-in images; those numbers only check the code and must not go into the paper.

## The scheme
**Monolithic (v1).** nonce N (random, 16 B); H = SHA-256(image). HKDF(master_key, salt=N, info=H) gives AES key, chaos seeds, GCM IV. Bytes are permuted (Logistic map), diffused (Sine-map keystream + XOR chaining), then sealed with AES-256-GCM. H is sent encrypted under a key derived from (master_key, N). The receiver recovers H, re-derives the session, decrypts, inverts the chaos stage and checks SHA-256 against H.

**Tiled (v2).** Same key schedule, but the image is cut into T x T tiles. Every tile gets its own chaos seeds and GCM IV (fixed field || tile counter), is scrambled, and sealed with its own tag; the tile index and header are bound into the tag as associated data. Tiles are transmitted in a chaotic, key-dependent order. Result:
- a modified, swapped or damaged tile is detected and localised; every other tile is still recovered bit-exactly (failed tiles are zero-filled and flagged, never shown as wrong pixels)
- a burst of lost packets becomes scattered tiles instead of one large hole
- the image-dependent key still makes every tile change when one pixel changes (global avalanche)
- cost: 16 bytes per tile plus a small header (about 1.9% at T=32 for 256x256)

## What the experiments show (and what they do not)
Findings from the synthetic code check; **re-measure on real X-rays before writing any number**:
1. Entropy, correlation and chi-square are near ideal for every variant that contains AES-GCM or a SHA-256 keyed chaos stage. The chaos layer does not improve them over AES-GCM. Do not claim "better entropy".
2. In the NPCR/UACI test (same key and nonce, one pixel changed): chaos with a fixed key is weak (NPCR 46%, UACI 0.2%); plain AES-GCM gives about 0 because keystream is reused with a fixed nonce (this shows nonce-reuse danger, not a GCM weakness); the tiled scheme WITHOUT the SHA-256 image key gives about 1% because tiles are independent; with the image key it gives 99.6%. In tiled mode the image-dependent key is therefore what provides global avalanche.
3. Dual vs single chaotic map: no measurable difference in any metric. Treat the second map as a design choice, not as a security gain. Key space is bounded by the 256-bit master key, not by the maps.
4. Chaotic interleaving clearly shrinks the largest lost region after a burst. The PSNR benefit after estimating lost tiles was small and not consistent at low loss rates on synthetic data; check it on real data and report what you see.
5. Speed: the chaos stage is pure Python and is far slower than hardware AES. Do not claim "lightweight" or "faster than AES". Code uses full AES-256.
6. Security is empirical for the chaos stage; AES-GCM and HKDF carry the formal guarantees. Threat model: network attacker who does not know the master key. Master key must be shared beforehand; if it leaks, everything is exposed.
7. Tiled mode assumes record positions are known to the receiver (packet framing). The control block (header and encrypted hash, about 200 bytes) must arrive intact; send it over a reliable path or repeat it.
8. DICOM helpers (`encrypt_dicom`) were not run (pydicom could not be installed in the build environment); 16-bit arrays were tested. Test DICOM yourself before claiming it.
9. Timings are from one CPU (simulation only, no IoT hardware).

## Datasets
Main: Kaggle "Chest X-Ray Images (Pneumonia)" (8-bit JPEG; cite the dataset page). JPEG is already lossy, so "lossless" means decrypt(encrypt(x)) == x for the array fed to the encryptor. Optional: 16-bit DICOM files, read natively by `evaluate.py`.

## Closest prior work (read before writing the novelty claim)
Poetro, Adi, Widodo, *Block-wise Authenticated DNA-based Image Encryption with Tamper Localization using HKDF-Derived Keys*, J. Comput. Theories Appl. 4(1), 2026, doi:10.62411/jcta.16605.
It already has: plaintext-hash-coupled per-block seeds, per-block HMAC tags, tamper localization, chest X-rays, NPCR ~99.6%. So these are **not** our novelty. See `docs/CLAIMS_AND_POSITIONING.md`.
`evaluate_resilience.py` compares against a Poetro-style baseline (our chaos stage as the core, their authentication architecture) and a no-chaos tiled AES-GCM baseline. Their DNA stage is not re-implemented, so compare architectures, not their reported numbers.

## FEC (new)
`encrypt_tiled(..., fec=m)` appends m Reed-Solomon (Cauchy, GF(256)) parity records over the tile records; parity records are AES-GCM authenticated like tiles. Damaged tiles are known erasures (their tags fail), so any m of them are repaired bit-exactly and the end-to-end SHA-256 still has to match. `decrypt_tiled(pkg, key, report={})` fills `report["failed_before_fec"]` so tampering/loss stays visible even when repaired. Limit: tiles + m <= 256 (T=32 on 256x256 is fine; use bigger T for bigger images).
`evaluate_resilience.py` section 6 measures whole-image exact recovery vs BER / burst for m = 0, 4, 8, 16 and compares with simulated selective retransmission.
Two receiver modes for medical use: **diagnostic** (release only if every tile is verified/repaired and the hash matches) and **preview** (verified tiles only, failed tiles flagged; never inpainted for clinical use).

## Image-quality metrics and cryptanalysis (evaluate_attacks.py)

    python evaluate_attacks.py --data path/to/xray_folder --n 100 --attack-n 20 --size 256 --out results_attacks

Writes `attacks_report.md`, `attacks_results.json`, `fig_histogram_analysis.png` and `fig_correlation_scatter.png`.
Covers MSE/PSNR/SSIM, global and local Shannon entropy (with a random-bytes control), histogram variance and chi-square,
adjacent-pixel correlation, NPCR/UACI with critical values, key and nonce sensitivity, key space, and the attacks:
ciphertext-only, chosen-plaintext (degenerate images), known-plaintext under nonce reuse, tamper/splice/swap/truncation/replay,
salt-and-pepper noise and data-cut, with and without FEC. Without `--data` it runs on synthetic images (code check only).
