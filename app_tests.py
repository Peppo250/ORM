"""In-app test suite for the ORM Texture Stego desktop app (Tests menu).

Each test declares its parameters (so the UI can build a form), a quick-mode override, and a run(params, ctx)
function returning a Result.  No Tk here: the same tests run from the app, from tests/test_app_tests.py, and from
the command line:

    python app_tests.py                 # run every test with defaults
    python app_tests.py --quick         # reduced trials
    python app_tests.py roundtrip tamper --json report.json
"""
from __future__ import annotations

import io
import json
import platform
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable

import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidTag

from orm_hbre import glc
from orm_hbre import seccore
from orm_hbre.compress import bc1_compress_decompress, bc7_approx_compress_decompress


# =================================================================================== framework
@dataclass
class Param:
    name: str
    label: str
    kind: str                  # choice | int | float | bool | multi | text
    default: Any
    choices: tuple = ()
    lo: float | None = None
    hi: float | None = None
    help: str = ""

    def coerce(self, v):
        if self.kind == "int":
            v = int(v)
        elif self.kind == "float":
            v = float(v)
        elif self.kind == "bool":
            v = bool(v)
        elif self.kind == "choice":
            v = type(self.choices[0])(v) if self.choices else v
            if v not in self.choices:
                raise ValueError(f"{self.label}: {v!r} is not one of {self.choices}")
            return v
        elif self.kind == "multi":
            v = [x for x in v if x in self.choices]
            if not v:
                raise ValueError(f"{self.label}: select at least one option")
            return v
        else:
            v = str(v)
        if self.lo is not None and v < self.lo or self.hi is not None and v > self.hi:
            raise ValueError(f"{self.label}: {v} is outside {self.lo}..{self.hi}")
        return v


class Cancelled(Exception):
    pass


class Ctx:
    """What a test may use while it runs: log(), progress(), check() (raises Cancelled when Stop was pressed)."""

    def __init__(self, log: Callable[[str], None] = print, progress: Callable[[int, int], None] = lambda i, n: None,
                 cancel: threading.Event | None = None):
        self._log, self._progress, self._cancel = log, progress, cancel or threading.Event()

    def log(self, msg: str):
        self._log(msg)

    def progress(self, i: int, n: int):
        self._progress(i, n)

    def check(self):
        if self._cancel.is_set():
            raise Cancelled()


@dataclass
class Result:
    test_id: str
    name: str
    status: str                # PASS | FAIL | SKIP | ERROR | CANCELLED
    seconds: float
    summary: str
    params: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)


@dataclass
class TestCase:
    id: str
    name: str
    category: str
    description: str
    params: list
    fn: Callable
    quick: dict = field(default_factory=dict)

    def defaults(self, quick: bool = False) -> dict:
        d = {p.name: p.default for p in self.params}
        if quick:
            d.update(self.quick)
        return d

    def validate(self, values: dict) -> dict:
        out = {}
        for p in self.params:
            out[p.name] = p.coerce(values.get(p.name, p.default))
        return out


REGISTRY: dict[str, TestCase] = {}


def register(id, name, category, description, params=(), quick=None):
    def deco(fn):
        REGISTRY[id] = TestCase(id, name, category, description, list(params), fn, quick or {})
        return fn
    return deco


def run_test(test_id: str, values: dict | None = None, ctx: Ctx | None = None, quick: bool = False) -> Result:
    tc = REGISTRY[test_id]
    ctx = ctx or Ctx()
    t = time.perf_counter()
    try:
        params = tc.validate({**tc.defaults(quick), **(values or {})})
    except (ValueError, TypeError) as exc:
        return Result(tc.id, tc.name, "ERROR", 0.0, f"Invalid settings: {exc}", dict(values or {}))
    try:
        status, summary, details = tc.fn(params, ctx)
    except Cancelled:
        status, summary, details = "CANCELLED", "Stopped by user", {}
    except Exception as exc:  # noqa: BLE001 — a crashing test is a reported ERROR, not an app crash
        status, summary, details = "ERROR", f"{type(exc).__name__}: {exc}", {}
    return Result(tc.id, tc.name, status, round(time.perf_counter() - t, 2), summary, params, details)


# =================================================================================== helpers
def _png(rgb: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(b, "PNG")
    return b.getvalue()


def _rgb(png: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


CHROMA = {"4:4:4": 0, "4:2:0": 2}     # PIL subsampling codes; the paper's JPEG results use 4:4:4


def _jpeg(rgb: np.ndarray, q: int, chroma: str = "4:4:4") -> np.ndarray:
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=int(q), subsampling=CHROMA[chroma])
    return _rgb(b.getvalue())


def _key(rng) -> str:
    return "t-" + rng.bytes(12).hex()


def _valid(basis: str, size: int, tier: str) -> str | None:
    """None if the combination exists, else the reason."""
    try:
        glc.capacity(size, basis, tier)
    except (ValueError, KeyError) as exc:
        return str(exc) or f"{basis}/{size}/{tier} is not available"
    if tier == "std" and size not in glc.SIZES_BY_BASIS[basis]:
        return f"{basis} noise is not offered at {size} px"
    return None


def _outcome_counts(outcomes):
    return {k: sum(1 for o in outcomes if o == k) for k in ("OK", "REJECT", "WRONG")}




SIZES = (128, 256, 512)
BASES = tuple(glc.available_bases())     # standard generators first, then calibrated presets (experimental)
TIERS = ("std", "robust")


# =================================================================================== tests
@register("roundtrip", "Round-trip (hide → reveal)", "Correctness",
          "Hides random payloads at a chosen fraction of capacity and checks the revealed bytes are identical. "
          "Also reports encode/decode time and PNG size.",
          [Param("basis", "Noise basis", "choice", "gradient", BASES),
           Param("size", "Cover size (px)", "choice", 128, SIZES),
           Param("tier", "Tier", "choice", "std", TIERS, help="robust: gradient basis, 256 or 512 px"),
           Param("trials", "Trials", "int", 3, lo=1, hi=100),
           Param("load", "Payload (fraction of capacity)", "float", 1.0, lo=0.01, hi=1.0),
           Param("custom_metallic", "Restyle metallic layer before decoding", "bool", False,
                 help="random metallic style; must not affect decoding")],
          quick={"trials": 1})
def t_roundtrip(p, ctx):
    why = _valid(p["basis"], p["size"], p["tier"])
    if why:
        return "SKIP", why, {}
    cap = glc.capacity(p["size"], p["basis"], p["tier"])["max_container_bytes"]
    n = max(1, int(p["load"] * (cap - 2)))
    rng = np.random.default_rng()
    ok, enc, dec, sizes = 0, [], [], []
    for i in range(p["trials"]):
        ctx.check(); ctx.progress(i, p["trials"])
        data, key = rng.bytes(n), _key(rng)
        t = time.perf_counter()
        png = glc.encode_png(data, key, compress=False, size=p["size"], basis=p["basis"], tier=p["tier"])
        if p["custom_metallic"]:
            from orm_hbre.metallic import MetallicStyle, restyle_png
            png = restyle_png(png, MetallicStyle(coverage=float(rng.random()), octaves=int(rng.integers(1, 9)),
                                                 scale=int(rng.integers(2, 17)), strength=float(rng.random())))
        enc.append(time.perf_counter() - t)
        t = time.perf_counter()
        _, out, _ = glc.decode_any(png, key)
        dec.append(time.perf_counter() - t)
        good = out == data
        ok += good; sizes.append(len(png))
        ctx.log(f"  trial {i + 1}: {'OK' if good else 'MISMATCH'}  ({n} B, encode {enc[-1]:.1f} s, decode {dec[-1]:.1f} s)")
    ctx.progress(p["trials"], p["trials"])
    det = dict(payload_bytes=n, capacity_bytes=cap - 2, ok=ok, trials=p["trials"], encode_s_mean=round(float(np.mean(enc)), 2),
               decode_s_mean=round(float(np.mean(dec)), 2), png_bytes_mean=int(np.mean(sizes)))
    return ("PASS" if ok == p["trials"] else "FAIL",
            f"{ok}/{p['trials']} identical, {n} B each, encode {det['encode_s_mean']} s / decode {det['decode_s_mean']} s", det)


@register("capacity", "Capacity table", "Correctness",
          "Lists the usable payload of every generator / size / tier combination, and checks that capacity grows with "
          "cover size for the standard generators. Experimental presets are calibrated per size and need not be "
          "monotonic (cover selection still picks the smallest size that fits).")
def t_capacity(p, ctx):
    rows, okmono, nonmono = [], True, []
    for tier in TIERS:
        for basis in BASES:
            prev, standard = 0, glc.split_basis(basis)[1] == "standard"
            for s in (128, 256, 512, 1024):
                ctx.check()
                if _valid(basis, s, tier):
                    continue
                c = glc.capacity(s, basis, tier)
                b = c["max_container_bytes"] - 2
                if b <= prev:
                    if standard:
                        okmono = False
                    else:
                        nonmono.append(f"{basis} {s} px")
                prev = b
                rows.append(dict(tier=tier, basis=basis, size=s, payload_bytes=b, bits_per_pixel=round(8 * b / s / s, 3)))
                ctx.log(f"  {tier:<7}{basis:<18}{s:>5} px  {b:>7} B  {8 * b / s / s:.3f} bit/px")
    note = f"; presets not monotonic at: {', '.join(nonmono)}" if nonmono else ""
    return ("PASS" if okmono and rows else "FAIL",
            f"{len(rows)} configurations, standard capacity grows with size: {okmono}{note}", {"rows": rows, "presets_non_monotonic": nonmono})


@register("scaling", "Cover size follows payload", "Correctness",
          "For each payload size, checks the app picks the smallest cover that fits, splits across several textures when "
          "needed, and that the result decodes.",
          [Param("basis", "Noise basis", "choice", "gradient", BASES),
           Param("sizes", "Payload sizes (bytes, comma separated)", "text", "100, 3000, 9000",
                 help="random (incompressible) bytes")],
          quick={"sizes": "100, 3000"})
def t_scaling(p, ctx):
    try:
        sizes = [int(x) for x in p["sizes"].replace(";", ",").split(",") if x.strip()]
    except ValueError:
        return "ERROR", "Payload sizes must be whole numbers separated by commas", {}
    if not sizes or min(sizes) < 1 or max(sizes) > 200_000:
        return "ERROR", "Payload sizes must be between 1 and 200000 bytes", {}
    rng, rows, allok = np.random.default_rng(), [], True
    for i, n in enumerate(sizes):
        ctx.check(); ctx.progress(i, len(sizes))
        data, key = rng.bytes(n), _key(rng)
        plan = glc.plan(len(glc.pack_container(data, "")), p["basis"])
        if plan["covers"] == 1:
            png = glc.encode_png(data, key, basis=p["basis"])
            got = Image.open(io.BytesIO(png)).size[0]
            smallest = next(s for s in glc.SIZES_BY_BASIS[p["basis"]]
                            if len(glc.pack_container(data, "")) <= glc.capacity(s, p["basis"])["max_container_bytes"])
            ok = got == smallest and glc.decode_any(png, key)[1] == data
            rows.append(dict(payload=n, cover=got, expected=smallest, covers=1, ok=ok))
            ctx.log(f"  {n:>7} B -> {got} px (smallest fitting {smallest})  {'OK' if ok else 'FAIL'}")
        else:
            pngs = glc.encode_multi(data, key, basis=p["basis"])
            ok = glc.decode_multi_any(pngs, key)[1] == data
            rows.append(dict(payload=n, covers=len(pngs), ok=ok))
            ctx.log(f"  {n:>7} B -> {len(pngs)} textures  {'OK' if ok else 'FAIL'}")
        allok &= ok
    ctx.progress(len(sizes), len(sizes))
    return ("PASS" if allok else "FAIL", f"{sum(r['ok'] for r in rows)}/{len(rows)} payload sizes correct", {"rows": rows})


PAYLOADS = ("short text", "unicode text", "random binary", "compressible text", "named file", "split over textures")


@register("payloads", "Payload types", "Correctness",
          "Round-trips different kinds of payload, including a file whose name must be restored and a message split "
          "over several textures.",
          [Param("types", "Payload types", "multi", list(PAYLOADS), PAYLOADS),
           Param("binary_bytes", "Random binary size (bytes)", "int", 1000, lo=1, hi=15000)],
          quick={"types": ["short text", "unicode text", "named file"]})
def t_payloads(p, ctx):
    rng, rows = np.random.default_rng(), []
    for i, kind in enumerate(p["types"]):
        ctx.check(); ctx.progress(i, len(p["types"]))
        key, name = _key(rng), ""
        if kind == "short text":
            data = b"hello"
        elif kind == "unicode text":
            data = "Grüße · 你好 · नमस्ते · ✓".encode()
        elif kind == "random binary":
            data = rng.bytes(p["binary_bytes"])
        elif kind == "compressible text":
            data = b"the quick brown fox jumps over the lazy dog " * 200
        elif kind == "named file":
            data, name = rng.bytes(300), "report.pdf"
        else:
            data = rng.bytes(3000)
            pngs = glc.encode_multi(data, key, name="part.bin", max_size=128)
            nm, out, _ = glc.decode_multi_any(pngs, key)
            ok = out == data and nm == "part.bin"
            rows.append(dict(kind=kind, bytes=len(data), textures=len(pngs), ok=ok))
            ctx.log(f"  {kind:<20} {len(data):>6} B over {len(pngs)} textures  {'OK' if ok else 'FAIL'}")
            continue
        png = glc.encode_png(data, key, name=name)
        nm, out, _ = glc.decode_any(png, key)
        ok = out == data and nm == name
        rows.append(dict(kind=kind, bytes=len(data), cover=Image.open(io.BytesIO(png)).size[0], ok=ok))
        ctx.log(f"  {kind:<20} {len(data):>6} B  {'OK' if ok else 'FAIL'}")
    ctx.progress(len(p["types"]), len(p["types"]))
    good = sum(r["ok"] for r in rows)
    return ("PASS" if good == len(rows) else "FAIL", f"{good}/{len(rows)} payload types round-trip", {"rows": rows})


@register("wrongkey", "Wrong-key rejection", "Security",
          "Hides a message, then tries random wrong keys. Passes only if no wrong key is ever accepted. The geometric "
          "search is the slow robust-tier recovery path (~20 s per key).",
          [Param("basis", "Noise basis", "choice", "gradient", BASES),
           Param("size", "Cover size (px)", "choice", 128, (128, 256)),
           Param("keys", "Wrong keys to try", "int", 10, lo=1, hi=500),
           Param("geometry", "Include geometric search", "bool", False)],
          quick={"keys": 3})
def t_wrongkey(p, ctx):
    rng = np.random.default_rng()
    key = _key(rng)
    png = glc.encode_png(b"wrong-key test", key, basis=p["basis"], size=p["size"])
    accepted, times = 0, []
    for i in range(p["keys"]):
        ctx.check(); ctx.progress(i, p["keys"])
        t = time.perf_counter()
        try:
            glc.decode_payload(png, _key(rng), p["basis"], geometry=p["geometry"])
            accepted += 1
            ctx.log(f"  wrong key {i + 1}: ACCEPTED (failure)")
        except (InvalidTag, ValueError):
            pass
        times.append(time.perf_counter() - t)
    ctx.progress(p["keys"], p["keys"])
    right = glc.decode_payload(png, key, p["basis"])[1] == b"wrong-key test"
    det = dict(wrong_keys=p["keys"], accepted=accepted, right_key_ok=right, reject_s_mean=round(float(np.mean(times)), 2))
    ctx.log(f"  right key still works: {right}; mean rejection time {det['reject_s_mean']} s")
    return ("PASS" if accepted == 0 and right else "FAIL",
            f"{accepted}/{p['keys']} wrong keys accepted; right key OK: {right}; {det['reject_s_mean']} s per rejection", det)


TAMPER = ("flip pixels", "overwrite patch", "add noise", "swap channels")


@register("tamper", "Tamper detection", "Security",
          "Changes the texture after it was made and decodes it. The codec may recover (error correction) or refuse, "
          "but must never return wrong data. Passes if WRONG = 0.",
          [Param("basis", "Noise basis", "choice", "gradient", BASES),
           Param("size", "Cover size (px)", "choice", 128, (128, 256)),
           Param("mode", "Tampering", "choice", "flip pixels", TAMPER),
           Param("amount", "Amount (pixels / patch side / noise σ×10)", "int", 50, lo=1, hi=5000),
           Param("trials", "Trials", "int", 3, lo=1, hi=100)],
          quick={"trials": 1})
def t_tamper(p, ctx):
    rng, outcomes = np.random.default_rng(), []
    msg = b"tamper test payload"
    for i in range(p["trials"]):
        ctx.check(); ctx.progress(i, p["trials"])
        key = _key(rng)
        x = _rgb(glc.encode_png(msg, key, basis=p["basis"], size=p["size"]))
        S, a = x.shape[0], p["amount"]
        if p["mode"] == "flip pixels":
            ys, xs = rng.integers(0, S, a), rng.integers(0, S, a)
            x[ys, xs, rng.integers(0, 2, a)] ^= rng.integers(1, 256, a).astype(np.uint8)
        elif p["mode"] == "overwrite patch":
            s = min(a, S); y0, x0 = rng.integers(0, S - s + 1, 2)
            x[y0:y0 + s, x0:x0 + s] = rng.integers(0, 256, (s, s, 3), dtype=np.uint8)
        elif p["mode"] == "add noise":
            x = np.clip(np.rint(x + rng.normal(0, a / 10, x.shape)), 0, 255).astype(np.uint8)
        else:
            x = x[:, :, [1, 0, 2]].copy()
        try:
            out = glc.decode_payload(_png(x), key, p["basis"], geometry=False)[1]
            outcomes.append("OK" if out == msg else "WRONG")
        except (InvalidTag, ValueError):
            outcomes.append("REJECT")
        ctx.log(f"  trial {i + 1}: {outcomes[-1]}")
    ctx.progress(p["trials"], p["trials"])
    c = _outcome_counts(outcomes)
    return ("PASS" if c["WRONG"] == 0 else "FAIL", f"OK {c['OK']} / REJECT {c['REJECT']} / WRONG {c['WRONG']}", c)


ATTACKS = ("BC7 (simulated)", "BC1 (simulated)", "JPEG", "Gaussian noise", "resize 0.5x and back",
           "rotate 90", "transpose", "mip downsize 0.5x")
_GEOMETRIC = {"rotate 90", "transpose", "mip downsize 0.5x"}


def _attack(name, x, q, sigma, rng, chroma="4:4:4"):
    if name == "BC7 (simulated)":
        return bc7_approx_compress_decompress(x)
    if name == "BC1 (simulated)":
        return bc1_compress_decompress(x)
    if name == "JPEG":
        return _jpeg(x, q, chroma)
    if name == "Gaussian noise":
        return np.clip(np.rint(x + rng.normal(0, sigma, x.shape)), 0, 255).astype(np.uint8)
    if name == "resize 0.5x and back":
        h, w = x.shape[:2]
        return np.array(Image.fromarray(x).resize((w // 2, h // 2), Image.BILINEAR).resize((w, h), Image.BILINEAR))
    if name == "rotate 90":
        return np.ascontiguousarray(np.rot90(x))
    if name == "transpose":
        return np.ascontiguousarray(x.transpose(1, 0, 2))
    if name == "mip downsize 0.5x":
        h, w = x.shape[:2]
        return np.array(Image.fromarray(x).resize((w // 2, h // 2), Image.BILINEAR))
    raise ValueError(name)


@register("robustness", "Robustness to attacks", "Robustness",
          "Applies the selected processing to fresh textures and decodes them. The robust tier is designed to survive "
          "compression, JPEG, noise and geometry; the standard tier is lossless-only and should REJECT. Passes if no "
          "attack ever produces wrong data.",
          [Param("tier", "Tier", "choice", "robust", TIERS),
           Param("size", "Cover size (px)", "choice", 256, (256, 512)),
           Param("attacks", "Attacks", "multi", list(ATTACKS), ATTACKS),
           Param("jpeg_quality", "JPEG quality", "int", 75, lo=10, hi=100),
           Param("jpeg_chroma", "JPEG chroma", "choice", "4:4:4", tuple(CHROMA),
                 help="4:4:4 as in the paper; 4:2:0 is the usual default and harsher"),
           Param("sigma", "Noise σ (grey levels)", "float", 2.0, lo=0.1, hi=20),
           Param("trials", "Trials per attack", "int", 2, lo=1, hi=50)],
          quick={"trials": 1, "attacks": ["BC7 (simulated)", "JPEG", "rotate 90"]})
def t_robustness(p, ctx):
    rng = np.random.default_rng()
    msg = b"robustness test"
    table, n, total = {}, 0, len(p["attacks"]) * p["trials"]
    for t in range(p["trials"]):
        key = _key(rng)
        base = _rgb(glc.encode_png(msg, key, basis="gradient", tier=p["tier"], size=p["size"]))
        for a in p["attacks"]:
            ctx.check(); ctx.progress(n, total); n += 1
            y = _attack(a, base.copy(), p["jpeg_quality"], p["sigma"], rng, p["jpeg_chroma"])
            try:
                out = glc.decode_payload(_png(y), key, "gradient", geometry=a in _GEOMETRIC)[1]
                o = "OK" if out == msg else "WRONG"
            except (InvalidTag, ValueError):
                o = "REJECT"
            table.setdefault(a, []).append(o)
            ctx.log(f"  trial {t + 1}  {a:<22} {o}")
    ctx.progress(total, total)
    counts = {a: _outcome_counts(v) for a, v in table.items()}
    wrong = sum(c["WRONG"] for c in counts.values())
    survived = sum(c["OK"] for c in counts.values())
    return ("PASS" if wrong == 0 else "FAIL",
            f"{survived}/{total} decoded, {total - survived - wrong} refused, {wrong} wrong ({p['tier']} tier)", {"by_attack": counts})


def _auc_matrix(neg: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Corrected AUC per feature column (ties handled by average ranks)."""
    from scipy.stats import rankdata
    x = np.vstack([neg, pos])
    rk = rankdata(x, axis=0)
    n0, n1 = len(neg), len(pos)
    a = (rk[n0:].sum(0) - n1 * (n1 + 1) / 2) / (n0 * n1)
    return np.maximum(a, 1 - a)


def _perm_test(neg: np.ndarray, pos: np.ndarray, perms: int, rng) -> tuple[float, np.ndarray]:
    """p-value of max-over-features corrected AUC under random relabelling (controls for testing many features)."""
    obs = _auc_matrix(neg, pos)
    x, n0 = np.vstack([neg, pos]), len(neg)
    hits = 0
    for _ in range(perms):
        idx = rng.permutation(len(x))
        hits += _auc_matrix(x[idx[:n0]], x[idx[n0:]]).max() >= obs.max()
    return (hits + 1) / (perms + 1), obs


@register("statistics", "Cover vs stego statistics", "Undetectability",
          "Generates honest covers and stego textures from the same generator and compares 8 statistics per image "
          "(mean, spread, Laplacian high-frequency energy, and the pairs-of-values histogram statistic, per channel). "
          "A label-permutation test on the largest AUC gives one p-value that accounts for all features. An "
          "LSB-replacement set is the positive control the test must catch. Passes if GLC is not significant at α. "
          "This is a quick check; the paper uses 300+ images and stronger detectors.",
          [Param("basis", "Noise basis", "choice", "gradient", BASES),
           Param("size", "Cover size (px)", "choice", 128, (128, 256)),
           Param("images", "Images per class", "int", 20, lo=5, hi=300),
           Param("alpha", "Significance level α", "float", 0.01, lo=0.001, hi=0.2),
           Param("permutations", "Permutations", "int", 1000, lo=100, hi=20000)],
          quick={"images": 10, "permutations": 300})
def t_statistics(p, ctx):
    S, basis, n = p["size"], p["basis"], p["images"]
    _, r, o, *_ = glc._layout(S, basis)
    cap_bits = glc.capacity(S, basis)["max_container_bytes"] * 8
    rng = np.random.default_rng()

    def feats(rg):
        out = []
        for ch in rg:
            c = ch.astype(float)
            lap = np.abs(4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]).mean()
            h = np.bincount(ch.ravel(), minlength=256).astype(float)
            a, b = h[0::2], h[1::2]
            m = (a + b) > 0
            pov = float(np.sum((a[m] - b[m]) ** 2 / (a[m] + b[m])) / ch.size)
            out += [c.mean(), c.std(), lap, pov]
        return out

    F = {"cover": [], "glc": [], "lsb": []}
    for i in range(n):
        ctx.check(); ctx.progress(i, n)
        cov = [o.to_u8(o.render(rng.standard_normal(o.n))), r.to_u8(r.render(rng.standard_normal(r.n)))]
        F["cover"].append(feats(cov))
        x = _rgb(glc.encode_png(rng.bytes(glc.capacity(S, basis)["max_container_bytes"] - 4), _key(rng),
                                compress=False, size=S, basis=basis))
        F["glc"].append(feats([x[:, :, 0], x[:, :, 1]]))
        cov2 = [o.to_u8(o.render(rng.standard_normal(o.n))), r.to_u8(r.render(rng.standard_normal(r.n)))]
        flat = np.concatenate([c.ravel() for c in cov2])
        idx = rng.permutation(flat.size)[:cap_bits]
        flat[idx] = (flat[idx] & 0xFE) | rng.integers(0, 2, cap_bits).astype(np.uint8)
        F["lsb"].append(feats([flat[:S * S].reshape(S, S), flat[S * S:].reshape(S, S)]))
    ctx.progress(n, n)
    names = [f"{ch}:{f}" for ch in ("occlusion", "roughness") for f in ("mean", "std", "Laplacian energy", "pairs-of-values")]
    C, G, L = (np.array(F[k]) for k in ("cover", "glc", "lsb"))
    ctx.log(f"  permutation test ({p['permutations']} relabellings)…")
    p_g, auc_g = _perm_test(C, G, p["permutations"], rng)
    ctx.check()
    p_l, auc_l = _perm_test(C, L, p["permutations"], rng)
    for j, nm in enumerate(names):
        ctx.log(f"  {nm:<30} GLC AUC {auc_g[j]:.3f}   LSB control AUC {auc_l[j]:.3f}")
    ctx.log(f"  max AUC: GLC {auc_g.max():.3f} (p = {p_g:.4f}),  LSB control {auc_l.max():.3f} (p = {p_l:.4f})")
    det = dict(images_per_class=n, features=names, auc_glc=dict(zip(names, np.round(auc_g, 3).tolist())),
               auc_lsb_control=dict(zip(names, np.round(auc_l, 3).tolist())), p_glc=round(p_g, 4), p_lsb_control=round(p_l, 4))
    note = "" if p_l < p["alpha"] else "; warning: the positive control was not detected either — use more images"
    return ("PASS" if p_g >= p["alpha"] else "FAIL",
            f"GLC max AUC {auc_g.max():.3f} (p = {p_g:.3f}) vs LSB control {auc_l.max():.3f} (p = {p_l:.3f}), α = {p['alpha']}{note}", det)


@register("kdf", "Key derivation (scrypt)", "Security",
          "Times the memory-hard key derivation and checks it is deterministic, key-sensitive and Unicode-normalised.",
          [Param("repeats", "Repeats", "int", 5, lo=1, hi=50)], quick={"repeats": 2})
def t_kdf(p, ctx):
    times = []
    for i in range(p["repeats"]):
        ctx.check(); ctx.progress(i, p["repeats"])
        t = time.perf_counter(); seccore.kdf("benchmark key"); times.append(time.perf_counter() - t)
    ctx.progress(p["repeats"], p["repeats"])
    same = seccore.kdf("abc") == seccore.kdf("abc")
    differs = seccore.kdf("abc") != seccore.kdf("abd")
    nfkc = seccore.kdf("ﬁle") == seccore.kdf("file")          # ligature normalises to "fi"
    ms = round(1000 * float(np.median(times)), 1)
    ctx.log(f"  scrypt N=2^16, r=8, p=1 (64 MiB): median {ms} ms; deterministic {same}; key-sensitive {differs}; NFKC {nfkc}")
    return ("PASS" if same and differs and nfkc else "FAIL", f"{ms} ms per derivation; deterministic, key-sensitive, NFKC-normalised",
            dict(median_ms=ms, deterministic=same, key_sensitive=differs, nfkc=nfkc))


# =================================================================================== reports
def environment() -> dict:
    return dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                frozen=bool(getattr(sys, "frozen", False)), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def report_json(results: list[Result], app_version: str = "") -> str:
    return json.dumps(dict(app_version=app_version, environment=environment(),
                           results=[asdict(r) for r in results]), indent=2, ensure_ascii=False, default=str)


def report_text(results: list[Result], app_version: str = "") -> str:
    env = environment()
    lines = [f"ORM Texture Stego {app_version} — test report", f"{env['time']}  Python {env['python']}  {env['platform']}", ""]
    for r in results:
        lines.append(f"[{r.status:<9}] {r.name}  ({r.seconds} s)")
        lines.append(f"            {r.summary}")
        if r.params:
            lines.append("            settings: " + ", ".join(f"{k}={v}" for k, v in r.params.items()))
    counts = {s: sum(r.status == s for r in results) for s in ("PASS", "FAIL", "ERROR", "SKIP", "CANCELLED")}
    lines += ["", "Total: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*", help=f"test ids (default: all): {', '.join(REGISTRY)}")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    ids = a.tests or list(REGISTRY)
    res = []
    for tid in ids:
        print(f"== {REGISTRY[tid].name}")
        res.append(run_test(tid, quick=a.quick, ctx=Ctx(log=print)))
        print(f"   -> {res[-1].status}: {res[-1].summary}")
    print(report_text(res))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            fh.write(report_json(res))
    sys.exit(0 if all(r.status in ("PASS", "SKIP") for r in res) else 1)
