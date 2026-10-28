"""
server.py
=========
Minimal Flask API server for the CA-HBRE GUI.

Run:  python3 server.py
Then open gui.html in a browser (served via the /  route).

Endpoints
---------
POST /api/generate    → generate ORM texture, compute + cache elig maps
POST /api/embed       → embed payload, return stego image as base64 PNG
POST /api/decode      → decode payload from stego image
GET  /api/capacity    → per-channel capacity for current texture

Performance notes
-----------------
Eligibility map computation dominates (≈12s for 512²/BC7).  The server
caches the maps keyed by (seed, size, matfrac, compressor, n_bins,
imbalance_tol, margin_frac) so repeated embed/decode calls on the same
texture are fast (< 1s after the first generate call).
"""

from __future__ import annotations
import base64, hashlib, io, json, struct, time
from functools import lru_cache

import numpy as np
from flask import Flask, request, jsonify, send_file
from PIL import Image

# ── Import pipeline ──────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from orm_hbre.procedural import generate_orm, ORMTexture
from orm_hbre.relabel import RelabelConfig
from orm_hbre.pipeline import (
    encode, decode, capacity_report,
    _compute_channel_eligs, CHANNEL_PRIORITY, EncodeResult
)
from orm_hbre.compress import apply_compression


app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ── State cache ──────────────────────────────────────────────────────────
_cache: dict = {}   # key → {tex, eligs, cover_png_b64, rep}

def _cache_key(body: dict) -> str:
    relevant = {k: body.get(k) for k in
                ("seed","size","matfrac","compressor","nbins","imbalance_tol","margin_frac")}
    return hashlib.md5(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def _orm_to_png_b64(orm: ORMTexture) -> str:
    rgb = orm.as_rgb_uint8()
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _ndarray_to_png_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _png_b64_to_ndarray(b64: str) -> np.ndarray:
    data = base64.b64decode(b64)
    img  = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(img)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse < 1e-10 else 10 * np.log10(255**2 / mse)


def _ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    ma, mb = a.mean(), b.mean()
    va = ((a - ma)**2).mean()
    vb = ((b - mb)**2).mean()
    vab = ((a - ma)*(b - mb)).mean()
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    return float((2*ma*mb + C1)*(2*vab + C2) / ((ma**2 + mb**2 + C1)*(va + vb + C2)))


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file("gui.html")


@app.post("/api/generate")
def api_generate():
    body = request.json or {}
    seed     = int(body.get("seed",      42))
    size     = int(body.get("size",     512))
    matfrac  = float(body.get("matfrac", 0.35))
    comp     = body.get("compressor",   "BC7")
    nbins    = int(body.get("nbins",     32))
    imb_tol  = float(body.get("imbalance_tol", 0.08))
    mfrac    = float(body.get("margin_frac",   0.15))

    key = _cache_key({**body, "seed":seed,"size":size,"matfrac":matfrac,
                     "compressor":comp,"nbins":nbins,
                     "imbalance_tol":imb_tol,"margin_frac":mfrac})

    if key not in _cache:
        t0  = time.time()
        tex = generate_orm(shape=(size, size), seed=seed,
                           metallic_material_fraction=matfrac)
        config  = RelabelConfig(n_bins=nbins, imbalance_tolerance=imb_tol,
                                margin_fraction=mfrac)
        comp_fn = lambda img: apply_compression(img, comp)
        eligs   = _compute_channel_eligs(tex, comp_fn, config)
        rep     = capacity_report(tex, config, compressor=comp)
        elapsed = time.time() - t0

        _cache[key] = {
            "tex": tex, "eligs": eligs, "config": config,
            "compressor": comp, "rep": rep,
            "cover_b64": _orm_to_png_b64(tex),
            "elapsed": elapsed,
        }
    else:
        elapsed = 0.0

    c = _cache[key]
    return jsonify({
        "key": key,
        "cover_b64": c["cover_b64"],
        "capacity": c["rep"],
        "elapsed_s": round(elapsed, 2),
        "channel_stats": {
            ch: {
                "capacity_bits":  c["eligs"][ch].capacity_bits(),
                "eligible_frac":  round(c["eligs"][ch].eligible_fraction(), 4),
                "safe_bin_frac":  round(c["eligs"][ch].balance_report.safe_bin_fraction(), 4),
            } for ch in CHANNEL_PRIORITY
        },
    })


@app.post("/api/embed")
def api_embed():
    body     = request.json or {}
    key      = body.get("key")
    message  = body.get("message", "")
    password = body.get("password", "key")
    rs_nsym  = int(body.get("rs_nsym", 32))

    if key not in _cache:
        return jsonify({"error": "Generate texture first."}), 400

    c   = _cache[key]
    tex = c["tex"]
    cfg = c["config"]
    cmp = c["compressor"]

    payload = message.encode("utf-8")
    t0 = time.time()
    try:
        res = encode(tex, payload, password, cfg, compressor=cmp, rs_nsym=rs_nsym)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    elapsed = time.time() - t0

    cover_rgb = tex.as_rgb_uint8()
    stego_b64 = _ndarray_to_png_b64(res.stego_rgb)
    diff = np.clip(np.abs(cover_rgb.astype(int) - res.stego_rgb.astype(int)) * 10,
                   0, 255).astype(np.uint8)
    diff_b64 = _ndarray_to_png_b64(diff)

    # Per-channel metrics
    ch_metrics = {}
    for ch in CHANNEL_PRIORITY:
        idx = {"occlusion":0,"roughness":1,"metallic":2}[ch]
        orig = cover_rgb[:,:,idx].astype(float)
        stgo = res.stego_rgb[:,:,idx].astype(float)
        err  = np.abs(orig - stgo)
        ch_metrics[ch] = {
            "psnr":   round(_psnr(cover_rgb[:,:,idx:idx+1], res.stego_rgb[:,:,idx:idx+1]), 2),
            "max_err": round(float(err.max()), 1),
            "bits":    res.channel_caps.get(ch, 0),
        }

    return jsonify({
        "stego_b64":   stego_b64,
        "diff_b64":    diff_b64,
        "bits_used":   res.bits_used,
        "capacity":    res.capacity_bits,
        "channel_bits": res.channel_caps,
        "psnr":        round(_psnr(cover_rgb, res.stego_rgb), 2),
        "ssim":        round(_ssim_simple(cover_rgb, res.stego_rgb), 5),
        "channel_metrics": ch_metrics,
        "elapsed_s":   round(elapsed, 2),
    })


@app.post("/api/decode")
def api_decode():
    body      = request.json or {}
    key       = body.get("key")
    stego_b64 = body.get("stego_b64")
    password  = body.get("password", "key")
    ch_bits   = body.get("channel_bits")
    rs_nsym   = int(body.get("rs_nsym", 32))

    if key not in _cache:
        return jsonify({"error": "Generate texture first."}), 400
    if not stego_b64:
        return jsonify({"error": "No stego image provided."}), 400

    c   = _cache[key]
    tex = c["tex"]
    cfg = c["config"]
    cmp = c["compressor"]

    stego_rgb = _png_b64_to_ndarray(stego_b64)

    try:
        result = decode(stego_rgb, tex, password, cfg,
                        compressor=cmp, rs_nsym=rs_nsym,
                        channel_bits=ch_bits,
                        _precomputed_eligs=c["eligs"])
        plaintext = result.plaintext.decode("utf-8", errors="replace")
        return jsonify({
            "plaintext":  plaintext,
            "bits_recovered": result.bits_recovered,
            "success": True,
        })
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 200


# ───────────────────────── GLC: send one PNG + a key ─────────────────────────
from orm_hbre import glc as _glc
from cryptography.exceptions import InvalidTag as _InvalidTag


@app.route("/glc")
def glc_page():
    return send_file("glc.html")


@app.get("/api/glc/capacity")
def glc_capacity():
    return jsonify({b: {str(S): _glc.capacity(S, b)["max_container_bytes"] for S in _glc.SIZES_BY_BASIS[b]}
                    for b in _glc.SIZES_BY_BASIS})


@app.post("/api/glc/plan")
def glc_plan():
    n = int((request.json or {}).get("bytes", 0))
    return jsonify(_glc.plan(n + 2))


@app.post("/api/glc/encode")
def glc_encode():
    b = request.json or {}
    key = b.get("key", "")
    if not key:
        return jsonify({"error": "Enter a key."}), 400
    data = base64.b64decode(b["data_b64"]) if b.get("data_b64") else (b.get("text", "")).encode("utf-8")
    name = b.get("name", "")
    if not data:
        return jsonify({"error": "Nothing to hide."}), 400
    try:
        if b.get("robust"):
            pngs = [_glc.encode_png(data, key, name=name, basis="gradient", tier="robust")]
        else:
            pl = _glc.plan(len(_glc.pack_container(data, name)))
            pngs = [_glc.encode_png(data, key, name=name)] if pl["covers"] == 1 else _glc.encode_multi(data, key, name=name)
    except (ValueError, RuntimeError) as e:
        return jsonify({"error": str(e)}), 400
    from PIL import Image as _I
    sizes = [_I.open(io.BytesIO(p)).size[0] for p in pngs]
    return jsonify({"pngs_b64": [base64.b64encode(p).decode() for p in pngs], "sizes": sizes, "bytes_hidden": len(data)})


@app.post("/api/glc/decode")
def glc_decode():
    b = request.json or {}
    try:
        pngs = [base64.b64decode(x) for x in (b.get("pngs_b64") or [b["png_b64"]])]
        name, out = _glc.decode_payload(pngs[0], b.get("key", "")) if len(pngs) == 1 else _glc.decode_multi(pngs, b.get("key", ""))
    except _InvalidTag:
        return jsonify({"error": "Wrong key, or this image was changed after it was created."}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 200
    try:
        text = out.decode("utf-8") if not name or name.endswith((".txt", ".md")) else None
    except UnicodeDecodeError:
        text = None
    return jsonify({"data_b64": base64.b64encode(out).decode(), "text": text, "bytes": len(out), "name": name})


if __name__ == "__main__":
    print("CA-HBRE Server starting on http://localhost:8765")
    print("Open http://localhost:8765 in your browser.")
    app.run(host="0.0.0.0", port=8765, debug=False)
