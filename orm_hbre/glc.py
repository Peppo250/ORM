"""
glc.py — Generative Latent Coding (GLC): hide bytes (text / image / audio / any file) in a
procedurally generated ORM texture.  Send the PNG(s) + a key; the receiver needs nothing else.

    png        = encode_png(data, key, name="note.txt")      # size chosen from payload
    data, name = decode_payload(png, key)

Pipeline
    bytes -> container(flags,name,data[,zlib]) -> AES-256-GCM -> RS(255,255-nsym)
          -> XOR keyed whitening -> keyed interleave -> k-bit symbols -> lattice values
          -> fBm (value- or Perlin-gradient-noise) ORM channels -> PNG
Scaling
    cover size = smallest of (128, 256, 512, 1024) that fits the payload; larger payloads are
    split over several covers (encode_multi / decode_multi).  The receiver reads the size from the PNG.
Storage assumption: LOSSLESS PNG.
"""
from __future__ import annotations
import hashlib, io, json, struct, zlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.exceptions import InvalidTag

from .latent import LatentChannel, octave_specs, encode_lattice, decode_lattice
from . import seccore as sc
import os
import scipy.sparse as sp
from scipy.special import ndtri
from .ecc import encode_bytes_fixed, decode_bits, encoded_bit_length, max_payload_bytes
from .procedural import generate_orm

SIZES = (128, 256, 512, 1024)
RS_BLOCK = 2040
RS_NSYM = 48
MAX_ATTEMPTS = 8            # sender re-rolls a public counter until its own decode verifies
DEFAULT_BASIS = "gradient"  # "gradient" = Perlin-style gradient noise, "value" = value noise
_PUBLIC_SALT = b"CA-HBRE/GLC/v2/public-salt"


# ---------------------------------------------------------------- profile ----
def _n_rough(S): return int(np.floor(np.log2(S * 0.3125 / 5))) + 1     # finest lattice ~ S/3.2
def _n_occ(S):   return int(np.log2(S / 64)) + 1

# Calibrated bit loading (bits per lattice node) per (basis, size): (3 finest roughness octaves, occlusion octaves 1..).
# Derived from measured node-error sigma (experiments/calibrate_bitloading.py) and validated to raw BER <~0.3%.
_K_TABLE = {
    ("gradient", 128): ((4, 4, 4), (5,)),
    ("gradient", 256): ((4, 3, 3), (6, 6)),
    ("gradient", 512): ((3, 2, 2), (6, 6, 6)),
    ("value", 128): ((4, 3, 2), (4,)),
    ("value", 256): ((3, 2, 2), (3, 3)),
    ("value", 512): ((2, 2, 1), (3, 3, 3)),
    ("value", 1024): ((1, 1, 1), (3, 3, 2, 2)),
}
SIZES_BY_BASIS = {"gradient": (128, 256, 512), "value": (128, 256, 512, 1024)}   # gradient 1024 too heavy -> split

# Generator presets (EXPERIMENTAL, standard tier only).  A preset changes the per-layer octave persistence (how strong the
# fine detail of roughness / occlusion is) and has its own calibrated bit loading (experiments/exp38_generator_presets.py
# writes orm_hbre/presets_k.json).  A preset is addressed as a basis variant, e.g. "gradient-smooth"; the plain bases
# "gradient" / "value" are the standard generator of the paper and behave exactly as before.  Each preset is a different
# public generator: the paper's steganalysis covers only the standard one.
PRESETS = {"standard": dict(rough=0.55, occ=0.6, label="Standard (paper)"),
           "smooth": dict(rough=0.45, occ=0.5, label="Smooth: softer fine detail"),
           "detailed": dict(rough=0.65, occ=0.7, label="Detailed: stronger fine detail")}
PRESET_IDS = tuple(PRESETS)
NOISES = ("gradient", "value")


def split_basis(basis: str) -> tuple[str, str]:
    """'gradient-smooth' -> ('gradient', 'smooth'); 'value' -> ('value', 'standard')."""
    noise, _, preset = basis.partition("-")
    preset = preset or "standard"
    if noise not in NOISES or preset not in PRESETS:
        raise ValueError(f"unknown basis {basis!r}")
    return noise, preset


def join_basis(noise: str, preset: str = "standard") -> str:
    return noise if preset == "standard" else f"{noise}-{preset}"


def register_preset_k(basis: str, size: int, kr3, ko3) -> None:
    """Install a calibrated bit loading for a preset basis at one size."""
    split_basis(basis)
    _K_TABLE[(basis, size)] = (tuple(int(k) for k in kr3), tuple(int(k) for k in ko3))
    SIZES_BY_BASIS[basis] = tuple(sorted(set(SIZES_BY_BASIS.get(basis, ())) | {size}))
    _cache.pop((size, basis, "std"), None)


def available_bases() -> list[str]:
    """Every basis with at least one calibrated size (standard first)."""
    return [b for b in SIZES_BY_BASIS if SIZES_BY_BASIS[b]]


# Robust tier: payload ONLY in coarse roughness octaves (2 bits/node); every other octave is key-derived and subtracted.
# Survives BC7/BC1/JPEG/noise (and mild resize) at the cost of capacity.  Gradient basis, >=256 px.
_ROBUST = {256: (1, 2), 512: (1, 2, 3)}
RS_NSYM_TIER = {"std": 48, "robust": 64, "mm": 48}
TIERS = ("std", "robust", "mm")
# "mm": host generator that min-max-normalises each channel (affine recovered from key-derived carriers).  Bit loading = std minus the
# calibrated reductions of Exp 24b/24c (rough octaves, occlusion).  Supported: gradient 128/256, value 256.
_MM_DK = {("gradient", 128): ((2, 2, 2), 2), ("gradient", 256): ((2, 2, 1), 2), ("value", 256): ((0, 1, 1), 1)}


def _tl(tier): return {"std": "", "robust": "R", "mm": "M"}[tier]


def make_profile(size: int, basis: str = DEFAULT_BASIS, tier: str = "std") -> dict:
    nr, no = _n_rough(size), _n_occ(size)
    if tier == "robust":
        if basis != "gradient" or size not in _ROBUST:
            raise ValueError("robust tier: gradient basis, sizes 256/512 only")
        return dict(size=size, basis=basis, noise=2.0, rough=dict(octs=(nr, 5, 0.55), k={o: 2 for o in _ROBUST[size]}),
                    occ=dict(octs=(no, 3, 0.6), k={}))
    noise, preset = split_basis(basis)
    if (basis, size) not in _K_TABLE:
        raise ValueError(f"generator {basis!r} is not calibrated for {size} px")
    kr3, ko3 = _K_TABLE[(basis, size)]
    if tier == "mm":
        if (basis, size) not in _MM_DK: raise ValueError("min-max tier: gradient 128/256 and value 256 only")
        dr, do = _MM_DK[(basis, size)]
        kr3 = tuple(k - d for k, d in zip(kr3, dr)); ko3 = tuple(max(0, k - do) for k in ko3)
    kr = {nr - 3 + i: k for i, k in enumerate(kr3) if nr - 3 + i >= 1}
    ko = {1 + i: k for i, k in enumerate(ko3)}
    pr = PRESETS[preset]
    return dict(size=size, basis=basis, noise=0.29,
                rough=dict(octs=(nr, 5, pr["rough"]), k=kr), occ=dict(octs=(no, 3, pr["occ"]), k=ko))


_cache: dict = {}


def _ks(c: LatentChannel, kmap: dict) -> np.ndarray:
    ks = np.zeros(c.n, int)
    for o, k in kmap.items():
        ks[c.off[o]:c.off[o + 1]] = k
    return ks


def _layout(size: int, basis: str, tier: str = "std"):
    key = (size, basis, tier)
    if key not in _cache:
        p = make_profile(size, basis, tier); shape = (size, size)
        mm = tier == "mm"
        noise = split_basis(basis)[0]              # the noise family; the preset only changed the octave specs above
        r = LatentChannel("roughness", shape, octave_specs(*p["rough"]["octs"]), "sigmoid", noise, minmax=mm)
        o = LatentChannel("occlusion", shape, octave_specs(*p["occ"]["octs"]), "power", noise, minmax=mm)
        ksr, kso = _ks(r, p["rough"]["k"]), _ks(o, p["occ"]["k"])
        raw = int(ksr.sum() + kso.sum()); n_rs = (raw // RS_BLOCK) * RS_BLOCK
        _cache[key] = (p, r, o, ksr, kso, raw, n_rs)
    return _cache[key]


def _max_container(n_rs: int, nsym: int) -> int:
    """Exact: largest container length L such that AEAD(len4 + container) RS-encodes within n_rs bits.
    (v2 reused CA-HBRE's helper that sacrifices one RS block as a safety margin; GLC's layout is exact, so no margin is needed.)"""
    if n_rs <= 0: return 0
    lo, hi = 0, n_rs // 8
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if encoded_bit_length(sc.AEAD_OVERHEAD + 4 + mid, nsym) <= n_rs: lo = mid
        else: hi = mid - 1
    return lo if encoded_bit_length(sc.AEAD_OVERHEAD + 4 + lo, nsym) <= n_rs else 0


def capacity(size: int = 512, basis: str = DEFAULT_BASIS, tier: str = "std") -> dict:
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    return dict(size=size, basis=basis, tier=tier, raw_bits=raw, rs_aligned_bits=n_rs,
                max_container_bytes=_max_container(n_rs, RS_NSYM_TIER[tier]))


def plan(n_bytes: int, basis: str = DEFAULT_BASIS, min_size: int = SIZES[0]) -> dict:
    """Smallest cover that fits n_bytes of container data (or a multi-cover plan)."""
    for S in SIZES_BY_BASIS[basis]:
        if S >= min_size and n_bytes <= capacity(S, basis)["max_container_bytes"]:
            return dict(size=S, covers=1, per_cover=capacity(S, basis)["max_container_bytes"])
    top = SIZES_BY_BASIS[basis][-1]; big = capacity(top, basis)["max_container_bytes"]
    return dict(size=top, covers=-(-n_bytes // (big - 12)), per_cover=big)


# -------------------------------------------------------- key / primitives ----
FORMAT = 3
N_PRE_MAX = 400          # carrier nodes used by the vectorised id search


def _master(key: str) -> bytes:
    return sc.kdf(key)                                   # scrypt, memory-hard; one call per operation


def _stream(master: bytes, label: str, nbytes: int) -> bytes: return sc.stream(master, label, nbytes)
def _uniform(master: bytes, label: str, n: int) -> np.ndarray: return sc.uniform(master, label, n)
def _perm(master: bytes, n: int, label: str) -> np.ndarray: return sc.perm(master, n, label)
def _bits(b: bytes) -> np.ndarray: return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def _basis_code(basis: str) -> int:
    """1 = value, 2 = gradient (standard generator, unchanged); + 16 x preset index for presets, so a texture only
    authenticates under the generator it was made with."""
    try:
        noise, preset = split_basis(basis)
    except ValueError:
        return 0
    return {"value": 1, "gradient": 2}[noise] + 16 * PRESET_IDS.index(preset)


def _aad(size: int, basis: str, ident: int, tier: str = "std") -> bytes:
    return struct.pack("<BHBB", FORMAT, size, _basis_code(basis), TIERS.index(tier)) + struct.pack("<H", ident)


def _npre(nk: int) -> int:
    n = min(nk, N_PRE_MAX); return n - (n % 2)


def _uvec(master: bytes, ident: int, ks: np.ndarray, ch: str) -> np.ndarray:
    """Per-node uniforms: dither stream for payload nodes; carrier stream for key-derived (k=0) nodes.
    The first N_PRE_MAX carrier nodes come from the bulk stream so the receiver can screen all 2^16 ids at once."""
    u = sc.uniform(master, f"dither-{ch}/{ident}", len(ks))
    known = np.where(ks == 0)[0]; nk = len(known)
    if nk:
        npre = _npre(nk)
        lo = sc.bulk_uniform(master, f"carrier-{ch}", ident, 1, npre)[0] if npre else np.empty(0)
        hi = sc.uniform(master, f"carrier-hi-{ch}/{ident}", nk - npre) if nk > npre else np.empty(0)
        u[known] = np.concatenate([lo, hi])
    return u


# --------------------------------------------------------------- container ----
def pack_container(data: bytes, name: str = "", compress: bool = True) -> bytes:
    nb = name.encode("utf-8")[:255]
    body, flags = data, 0
    if compress:
        z = zlib.compress(data, 9)
        if len(z) < len(data):
            body, flags = z, 1
    return bytes([flags, len(nb)]) + nb + body


def unpack_container(c: bytes) -> tuple[str, bytes]:
    flags, nl = c[0], c[1]
    name = c[2:2 + nl].decode("utf-8", "replace"); body = c[2 + nl:]
    return name, (zlib.decompress(body) if flags & 1 else body)


# ------------------------------------------------------------ single cover ----
def _label(name, ctr): return f"{name}/{ctr}"


def _encode_attempt(container: bytes, key: str, master: bytes, ctr: int, size: int, basis: str, tier: str = "std"):
    """`ctr` is the 16-bit public attempt id."""
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    blob = sc.seal(master, ctr, _aad(size, basis, ctr, tier), struct.pack("<I", len(container)) + container)
    if encoded_bit_length(len(blob), RS_NSYM_TIER[tier]) > n_rs:
        raise ValueError("payload too large for this cover size")
    pay = encode_bytes_fixed(blob, n_rs, nsym=RS_NSYM_TIER[tier])
    full = np.empty(raw, np.uint8); full[:n_rs] = pay
    full[n_rs:] = _bits(_stream(master, _label("pad" + _tl(tier), ctr), (raw - n_rs + 7) // 8))[: raw - n_rs]
    full ^= _bits(_stream(master, _label("whiten" + _tl(tier), ctr), (raw + 7) // 8))[:raw]
    full = full[_perm(master, raw, _label("perm" + _tl(tier), ctr))]
    nr = int(ksr.sum())
    ur, uo = _uvec(master, ctr, ksr, "r" + _tl(tier)), _uvec(master, ctr, kso, "o" + _tl(tier))
    vr, vo = encode_lattice(full[:nr], ksr, ur), encode_lattice(full[nr:], kso, uo)
    seed = int.from_bytes(_stream(master, _label("metal-seed" + _tl(tier), ctr), 4), "little")
    metal = generate_orm((size, size), seed=seed).as_rgb_uint8()[:, :, 2]
    return np.stack([o.to_u8(o.render(vo)), r.to_u8(r.render(vr)), metal], -1)


def _carrier_check(img, master, ctr, size, basis, thresh=0.5, tier: str = "std") -> bool:
    """Full-resolution test on BOTH channels (independent evidence): do the coarse structures of roughness and
    occlusion match the key+id-derived carriers?  A performance filter only -- the AEAD tag is the security boundary."""
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    for c, ks, ch, nm in ((r, ksr, 1, "r" + _tl(tier)), (o, kso, 0, "o" + _tl(tier))):
        km = ks == 0
        if not km.any(): continue
        u = _uvec(master, ctr, ks, nm)
        v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u)
        pred = c.A[:, np.where(km)[0]] @ v0[km]
        q = img[:, :, ch].astype(float).ravel() / 255.0
        y = (c.shape_inv(q) - 0.5) * 2 * c.span
        ok = (q > 0) & (q < 1)
        if ok.sum() < 100: return False
        if not float(np.corrcoef(y[ok], pred[ok])[0, 1]) > thresh: return False
    return True


def _find_ids(img: np.ndarray, master: bytes, size: int, basis: str, topk: int = 4, chunk: int = 8192, tier: str = "std") -> list[int]:
    """Screen ALL 2^16 attempt ids at once: correlate the 16x16 block-mean roughness field with the block-mean
    prediction of the first carrier nodes under each id.  Returns the topk ids (best first)."""
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    known = np.where(ksr == 0)[0]; npre = _npre(len(known))
    q = img[:, :, 1].astype(float) / 255.0; valid = (q > 0) & (q < 1)
    y = (r.shape_inv(q) - 0.5) * 2 * r.span
    G = 16; blk = size // G
    cnt = valid.reshape(G, blk, G, blk).sum((1, 3)).astype(float)
    yb = ((y * valid).reshape(G, blk, G, blk).sum((1, 3)) / np.maximum(cnt, 1)).ravel()
    good = (cnt.ravel() > 0.5 * blk * blk)
    bid = ((np.arange(size) // blk)[:, None] * G + (np.arange(size) // blk)[None, :]).ravel()
    w = valid.ravel() / np.maximum(cnt.ravel()[bid], 1)
    Pool = sp.csr_matrix((w, (bid, np.arange(size * size))), shape=(G * G, size * size))
    B = (Pool @ r.A[:, known[:npre]]).toarray()[good].astype(np.float32)          # (blocks, npre)
    yc = (yb[good] - yb[good].mean()).astype(np.float32); yc /= (np.linalg.norm(yc) + 1e-12)
    best = []
    for s0 in range(0, sc.ID_SPACE, chunk):
        U = sc.bulk_uniform(master, "carrier-r" + _tl(tier), s0, chunk, npre)
        V = ndtri(np.clip(U, 1e-9, 1 - 1e-9)).astype(np.float32)
        P = V @ B.T; P -= P.mean(1, keepdims=True)
        cor = (P @ yc) / (np.linalg.norm(P, axis=1) + 1e-12)
        top = np.argsort(cor)[-topk:]; best += [(float(cor[i]), s0 + int(i)) for i in top]
    best.sort(reverse=True)
    return [i for _, i in best[:topk]]


def _decode_attempt(img: np.ndarray, key: str, master: bytes, ctr: int, size: int, basis: str, tier: str = "std") -> bytes:
    import reedsolo
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    ur, uo = _uvec(master, ctr, ksr, "r" + _tl(tier)), _uvec(master, ctr, kso, "o" + _tl(tier))
    got = []
    for c, ks, u, ch in ((r, ksr, ur, 1), (o, kso, uo, 0)):
        if int(ks.sum()) == 0: continue
        v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u)
        vh = c.estimate(img[:, :, ch], known_mask=(ks == 0), v_known=v0, noise_sigma_u8=p["noise"])
        got.append(np.concatenate([b for _, b in decode_lattice(vh, ks, u)]))
    tx = np.concatenate(got).astype(np.uint8) if got else np.empty(0, np.uint8)
    bits = np.empty(raw, np.uint8); bits[_perm(master, raw, _label("perm" + _tl(tier), ctr))] = tx
    bits ^= _bits(_stream(master, _label("whiten" + _tl(tier), ctr), (raw + 7) // 8))[:raw]
    try:
        plain = sc.open_(master, ctr, _aad(size, basis, ctr, tier), decode_bits(bits[:n_rs], nsym=RS_NSYM_TIER[tier]))
    except (reedsolo.ReedSolomonError, ValueError):
        raise InvalidTag()
    n = struct.unpack("<I", plain[:4])[0]
    return plain[4:4 + n]


def _to_png(rgb) -> bytes:
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(rgb, "RGB").save(b, format="PNG"); return b.getvalue()


def _from_png(png: bytes) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _encode_container(container: bytes, key: str, size: int, basis: str, verify: bool = True, ident: int | None = None, tier: str = "std") -> bytes:
    master = _master(key)
    for attempt in range(MAX_ATTEMPTS):
        i = int.from_bytes(os.urandom(2), "big") if (ident is None or attempt) else ident     # fresh random public id per attempt
        rgb = _encode_attempt(container, key, master, i, size, basis, tier)
        png = _to_png(rgb)
        if not verify:
            return png
        img = _from_png(png)
        try:
            if i in _find_ids(img, master, size, basis, tier=tier) and _decode_attempt(img, key, master, i, size, basis, tier) == container:
                return png
        except InvalidTag:
            pass
    raise RuntimeError("Could not produce a verifiable texture; shorten the message.")


def _translate(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift content by (dy, dx) pixels; vacated pixels become 0 (treated as missing by the estimator)."""
    H = img.shape[0]; out = np.zeros_like(img)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, H - dx), slice(dx, H)) if dx >= 0 else (slice(-dx, H), slice(0, H + dx))
    out[yd, xd] = img[ys, xs]; return out


def _estimate_shift(img, master, ident, size, basis, tier="robust", maxshift=24) -> tuple[int, int]:
    """Integer translation of the received image relative to the render under (key, id): FFT cross-correlation of the high-passed roughness
    field against the high-passed KEY-DERIVED (known) part of the field."""
    from scipy.ndimage import gaussian_filter
    p, r, o, ksr, kso, raw, n_rs = _layout(size, basis, tier)
    u = _uvec(master, ident, ksr, "r" + _tl(tier)); v0 = encode_lattice(np.zeros(int(ksr.sum()), np.uint8), ksr, u); km = ksr == 0
    K = (r.A[:, np.where(km)[0]] @ v0[km]).reshape(size, size)
    q = img[:, :, 1].astype(float) / 255.0; valid = (q > 0) & (q < 1)
    y = (r.shape_inv(q) - 0.5) * 2 * r.span * valid
    yh = (y - gaussian_filter(y, 3)) * valid; Kh = K - gaussian_filter(K, 3)
    C = np.fft.ifft2(np.fft.fft2(yh) * np.conj(np.fft.fft2(Kh))).real
    py, px = np.unravel_index(np.argmax(C), C.shape)
    dy, dx = (py if py < size // 2 else py - size), (px if px < size // 2 else px - size)
    return (int(dy), int(dx)) if max(abs(dy), abs(dx)) <= maxshift else (0, 0)


def _try_tiers(img, master, key, basis, tiers, shift: bool = False) -> bytes | None:
    size = img.shape[0]
    for tier in tiers:
        try: _layout(size, basis, tier)
        except ValueError: continue
        for i in _find_ids(img, master, size, basis, tier=tier):
            cands = []
            if shift and tier == "robust":
                dy, dx = _estimate_shift(img, master, i, size, basis, tier)
                if (dy, dx) != (0, 0): cands.append(_translate(img, -dy, -dx))
            cands.append(img)
            for use in cands:
                if not _carrier_check(use, master, i, size, basis, tier=tier):
                    continue
                try:
                    return _decode_attempt(use, key, master, i, size, basis, tier)
                except InvalidTag:
                    continue
    return None


def _dihedral(img: np.ndarray, k: int) -> np.ndarray:
    x = np.rot90(img, k % 4)
    return np.ascontiguousarray(x[:, ::-1] if k >= 4 else x)


def _decode_container(png: bytes, key: str, basis: str, tiers=("robust", "std", "mm"), geometry: bool = True,
                      master: bytes | None = None, standard: bool = True) -> bytes:
    """Decode with only the key.  Standard path: image has a supported size.  If that fails and `geometry` is on, the ROBUST tier is also
    tried after (a) resizing to each robust cover size (handles mip levels / rescaled copies) and (b) the 8 flips/rotations (handles transpose,
    rotate-90, mirror), (c) an integer translation (<=24 px) estimated from the key-derived fine octaves.  Scale+crop combinations are NOT handled.  Cost of a wrong key grows (up to ~10-30 s) because every hypothesis is searched."""
    from PIL import Image
    img = _from_png(png); master = master or _master(key)
    if img.shape[0] == img.shape[1] and img.shape[0] in SIZES:
        if standard:                       # standard=False: skip straight to geometric recovery (caller already tried it)
            out = _try_tiers(img, master, key, basis, tiers)
            if out is not None: return out
    elif not geometry:
        raise ValueError(f"Not a supported texture size ({img.shape[1]}x{img.shape[0]}); expected one of {SIZES}.")
    if geometry and basis == "gradient":
        for target in sorted(_ROBUST):
            base = img if img.shape[:2] == (target, target) else np.array(Image.fromarray(img).resize((target, target), Image.BILINEAR))
            for k in range(8):
                out = _try_tiers(_dihedral(base, k), master, key, basis, ("robust",), shift=True)
                if out is not None: return out
    raise InvalidTag()


# ---------------------------------------------------------------- public API ----
def encode_png(data: bytes, key: str, name: str = "", compress: bool = True,
               size: int | None = None, basis: str = DEFAULT_BASIS, verify: bool = True, tier: str = "std") -> bytes:
    """Hide `data`; cover size is chosen from the payload unless `size` is given."""
    c = pack_container(data, name, compress)
    if size is None:
        if tier == "robust":
            size = next((S for S in sorted(_ROBUST) if len(c) <= capacity(S, basis, tier)["max_container_bytes"]), None)
            if size is None: raise ValueError("Payload too large for the robust tier (max %d B at 512 px)." % capacity(512, basis, tier)["max_container_bytes"])
        else:
            pl = plan(len(c), basis)
            if pl["covers"] > 1:
                raise ValueError(f"Payload needs {pl['covers']} covers; use encode_multi().")
            size = pl["size"]
    if len(c) > capacity(size, basis, tier)["max_container_bytes"]:
        raise ValueError("Payload too large for this cover size/tier.")
    return _encode_container(c, key, size, basis, verify, tier=tier)


def decode_payload(png: bytes, key: str, basis: str = DEFAULT_BASIS, geometry: bool = True) -> tuple[str, bytes]:
    return unpack_container(_decode_container(png, key, basis, geometry=geometry))


def decode_png(png: bytes, key: str, basis: str = DEFAULT_BASIS) -> bytes:
    return decode_payload(png, key, basis)[1]


def encode_multi(data: bytes, key: str, name: str = "", compress: bool = True,
                 basis: str = DEFAULT_BASIS, verify: bool = True, max_size: int | None = None) -> list[bytes]:
    """Split a large payload across several covers (each chunk is sized to fit)."""
    c = pack_container(data, name, compress)
    max_size = max_size or SIZES_BY_BASIS[basis][-1]
    per = capacity(max_size, basis)["max_container_bytes"] - 12
    chunks = [c[i:i + per] for i in range(0, len(c), per)] or [b""]
    n = len(chunks); out = []; mid = os.urandom(8)
    for i, ch in enumerate(chunks):
        body = struct.pack("<HH8s", i, n, mid) + ch
        S = next((s for s in SIZES_BY_BASIS[basis] if s <= max_size and len(body) <= capacity(s, basis)["max_container_bytes"]), max_size)
        out.append(_encode_container(body, key, S, basis, verify))
    return out


def decode_any(png: bytes, key: str) -> tuple[str, bytes, str]:
    """Key-only decode when the noise basis is unknown -> (name, data, basis).
    Derives the key once and tries each hypothesis once: gradient standard, value standard, then gradient
    geometric recovery (robust tier only; value basis has no geometric path).  Raises InvalidTag on failure."""
    master = _master(key)
    hyps = [(b, False, True) for b in available_bases()] + [("gradient", True, False)]   # standard generators first, then presets
    for basis, geometry, standard in hyps:
        try:
            name, data = unpack_container(_decode_container(png, key, basis, geometry=geometry, master=master, standard=standard))
            return name, data, basis
        except (InvalidTag, ValueError):
            continue
    raise InvalidTag()


def decode_multi_any(pngs: list[bytes], key: str) -> tuple[str, bytes, str]:
    """decode_multi for an unknown basis -> (name, data, basis).  Split messages are always standard tier, so the
    (slow, robust-only) geometric search is skipped and the key is derived once."""
    master = _master(key)
    for basis in available_bases():
        try:
            name, data = decode_multi(pngs, key, basis, geometry=False, master=master)
            return name, data, basis
        except InvalidTag:          # ValueError ("Missing parts…", wrong size) is a real answer: let it surface
            continue
    raise InvalidTag()


def decode_multi(pngs: list[bytes], key: str, basis: str = DEFAULT_BASIS, geometry: bool = True,
                 master: bytes | None = None) -> tuple[str, bytes]:
    parts = {}
    master = master or _master(key)
    for png in pngs:
        b = _decode_container(png, key, basis, geometry=geometry, master=master); i, n, mid = struct.unpack("<HH8s", b[:12]); parts[i] = (n, b[12:], mid)
    mids = {v[2] for v in parts.values()}
    if len(mids) != 1:
        raise ValueError("Covers belong to different messages.")
    n = next(iter(parts.values()))[0]
    if sorted(parts) != list(range(n)):
        raise ValueError(f"Missing parts: have {sorted(parts)} of {n}.")
    return unpack_container(b"".join(parts[i][1] for i in range(n)))


# ---------------------------------------------------------------- presets ----
PRESETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets_k.json")


def _load_presets() -> None:
    """Install the calibrated bit loading of every generator preset (written by experiments/exp38_generator_presets.py)."""
    if not os.path.exists(PRESETS_FILE):
        return
    with open(PRESETS_FILE, encoding="utf-8") as fh:
        table = json.load(fh).get("k", {})
    for basis, sizes in table.items():
        for size, (kr3, ko3) in sizes.items():
            register_preset_k(basis, int(size), kr3, ko3)


_load_presets()
