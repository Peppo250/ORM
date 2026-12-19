#!/usr/bin/env python3
"""ORM Texture Stego — desktop app for the CA-HBRE / GLC research prototype.

Hide text or any file inside a procedurally generated PBR ORM texture (PNG), protected by a key,
and reveal it again with the same key.  The cover texture is generated for you and its size is
chosen from the payload size (128 / 256 / 512 px; large payloads are split over several PNGs).

Run:  python desktop_app.py        (or double-click the packaged ORMStego.exe)
"""
from __future__ import annotations

import io
import os
import re
import sys
import math
import queue
import secrets
import tempfile
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

if getattr(sys, "frozen", False):            # PyInstaller bundle
    BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from PIL import Image, ImageTk                       # noqa: E402
from cryptography.exceptions import InvalidTag       # noqa: E402
from orm_hbre import glc                             # noqa: E402
from orm_hbre.metallic import MetallicStyle, metallic_layer, restyle_png, to_u8   # noqa: E402
import app_tests                                     # noqa: E402

APP_NAME = "ORM Texture Stego"
APP_VERSION = "1.0.0"
REPO_URL = "https://github.com/Peppo250/ORM"
BASES = ("gradient", "value")                       # noise families; presets are variants of these (glc.PRESETS)
VIEWS = ("Combined (RGB)", "Occlusion (R)", "Roughness (G)", "Metallic (B)")


def preset_label(pid: str) -> str:
    lab = glc.PRESETS[pid]["label"]
    return lab if pid == "standard" else f"{lab} (experimental)"


def preset_id(label: str) -> str:
    return next((p for p in glc.PRESETS if preset_label(p) == label), "standard")


def describe_basis(basis: str) -> str:
    noise, preset = glc.split_basis(basis)
    return f"{noise} noise" + ("" if preset == "standard" else f", {preset} preset")

# ---- safety limits ---------------------------------------------------------------
MAX_COVERS = 32                     # ~480 kB of packed payload (gradient, 512 px covers); keeps runs to minutes
MAX_INPUT_FILE = 16 * 1024 * 1024   # refuse to load bigger files at all (protects the UI thread / memory)
MAX_PNG_FILE = 64 * 1024 * 1024     # texture files to reveal
MAX_PNG_SIDE = 4096                 # reject decompression-bomb / non-texture images before decoding
MIN_KEY_BITS = 60                   # below this, warn (the scrypt salt is public, so weak keys are cheap to guess)
Image.MAX_IMAGE_PIXELS = MAX_PNG_SIDE * MAX_PNG_SIDE


# =====================================================================================
# Core logic (no Tk) — kept separate so it can be tested headlessly (tests/test_desktop_app.py)
# =====================================================================================
def robust_sizes() -> tuple[int, ...]:
    return tuple(sorted(getattr(glc, "_ROBUST", (256, 512))))


def key_bits(key: str) -> float:
    """Rough entropy estimate (character-class model), for a strength hint only."""
    if not key:
        return 0.0
    pool = 0
    pool += 26 if re.search(r"[a-z]", key) else 0
    pool += 26 if re.search(r"[A-Z]", key) else 0
    pool += 10 if re.search(r"[0-9]", key) else 0
    pool += 33 if re.search(r"[^A-Za-z0-9]", key) else 0
    pool += 100 if any(ord(c) > 127 for c in key) else 0
    distinct = len(set(key))
    eff_len = min(len(key), distinct * 2)          # penalise "aaaaaaaa…"
    return eff_len * math.log2(max(pool, 2))


def new_key() -> str:
    """A strong random key: 5 groups of 4 URL-safe chars (~120 bits)."""
    raw = secrets.token_urlsafe(15)
    return "-".join(raw[i:i + 4] for i in range(0, 20, 4))


_WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_filename(name: str, fallback: str = "revealed.bin") -> str:
    """The stored file name comes from the payload — never let it pick a directory or a device."""
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip(" .")
    if not name or name.split(".")[0].upper() in _WIN_RESERVED:
        return fallback
    return name[:150]


def check_texture_file(path: str) -> None:
    """Cheap header-only sanity check before a (potentially slow) decode."""
    size = os.path.getsize(path)
    if size > MAX_PNG_FILE:
        raise ValueError(f"{os.path.basename(path)} is {human(size)} — too large to be a texture.")
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{os.path.basename(path)} is not a readable image ({exc}).") from None
    if max(w, h) > MAX_PNG_SIDE:
        raise ValueError(f"{os.path.basename(path)} is {w}×{h} px — larger than any texture this app makes.")


def atomic_write(path: str, data: bytes) -> None:
    """Write via a temp file + rename so a crash never leaves a half-written PNG."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def plan_for(data: bytes, name: str, basis: str, robust: bool, container: int | None = None) -> dict:
    """How big the generated cover will be for this payload.

    Returns dict(size, covers, container, capacity, ok, note).  Pass `container` (packed length) to skip
    re-compressing the payload."""
    if container is None:
        container = len(glc.pack_container(data, name))
    if robust:
        for s in robust_sizes():
            cap = glc.capacity(s, "gradient", "robust")["max_container_bytes"]
            if container <= cap:
                return dict(size=s, covers=1, container=container, capacity=cap, ok=True, note="")
        cap = glc.capacity(robust_sizes()[-1], "gradient", "robust")["max_container_bytes"]
        return dict(size=robust_sizes()[-1], covers=0, container=container, capacity=cap, ok=False,
                    note=f"Too large for the robust tier (max ~{cap} B after compression). Turn robust off.")
    p = glc.plan(container, basis)
    if p["covers"] > MAX_COVERS:
        return dict(size=p["size"], covers=p["covers"], container=container, capacity=p["per_cover"], ok=False,
                    note=f"Needs {p['covers']} textures; the limit is {MAX_COVERS} "
                         f"(~{human(MAX_COVERS * (p['per_cover'] - 12))} packed). Compress or split the file first.")
    return dict(size=p["size"], covers=p["covers"], container=container, capacity=p["per_cover"], ok=True, note="")


def hide(data: bytes, name: str, key: str, basis: str = glc.DEFAULT_BASIS, robust: bool = False) -> list[bytes]:
    """Return one or more PNG files (bytes) that carry `data`."""
    if not key:
        raise ValueError("Enter a key.")
    if not data:
        raise ValueError("Nothing to hide — type a message or choose a file.")
    if basis not in glc.available_bases():
        raise ValueError(f"Unknown or uncalibrated generator {basis!r}.")
    if robust and basis != "gradient":
        raise ValueError("The robust tier uses the standard gradient generator.")
    name = safe_filename(name, "") if name else ""
    container = len(glc.pack_container(data, name))
    p = plan_for(data, name, basis, robust, container)
    if not p["ok"]:
        raise ValueError(p["note"])
    if robust:
        return [glc.encode_png(data, key, name=name, basis="gradient", tier="robust")]
    if p["covers"] == 1:
        return [glc.encode_png(data, key, name=name, basis=basis)]
    return glc.encode_multi(data, key, name=name, basis=basis)


def reveal(pngs: list[bytes], key: str) -> tuple[str, bytes, str]:
    """Recover (name, data, basis_used) without knowing the noise basis.

    The key is derived once (scrypt) and every hypothesis is tried once, fast paths first.
    Raises InvalidTag if the key is wrong or the image(s) were altered."""
    if not key:
        raise ValueError("Enter the key.")
    if not pngs:
        raise ValueError("Choose the texture PNG(s) to reveal.")
    if len(pngs) > 1:
        name, data, basis = glc.decode_multi_any(pngs, key)
    else:
        name, data, basis = glc.decode_any(pngs[0], key)
    return (safe_filename(name) if name else ""), data, basis


def dpi_scale(widget) -> float:
    """Screen scaling relative to 96 dpi (1.0, 1.25, 1.5 …), so sizes written for 100 % look right everywhere."""
    try:
        return max(1.0, widget.winfo_fpixels("1i") / 96.0)
    except Exception:  # noqa: BLE001
        return 1.0


def fit_window(win, w: int, h: int, min_w: int, min_h: int) -> None:
    """Size a window for the screen's DPI, never larger than the screen, and centre it."""
    s = dpi_scale(win)
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    W, H = min(int(w * s), sw - 40), min(int(h * s), sh - 80)
    win.minsize(min(int(min_w * s), W), min(int(min_h * s), H))
    win.geometry(f"{W}x{H}+{max(0, (sw - W) // 2)}+{max(0, (sh - H) // 3)}")


def as_text(name: str, data: bytes) -> str | None:
    """The payload as text if it was a typed message (no file name) and is valid UTF-8."""
    if name:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def output_paths(path: str, n: int) -> list[str]:
    if n == 1:
        return [path]
    base, ext = os.path.splitext(path)
    return [f"{base}_{i + 1:03d}{ext or '.png'}" for i in range(n)]


def human(n: int) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


# =====================================================================================
# UI
# =====================================================================================
HELP_TEXT = """How it works

HIDE
 1. Type a message, or choose any file (text, image, audio, PDF…).
 2. Enter a key (password). The receiver needs exactly the same key.
 3. Click "Generate texture". A new ORM texture (R = occlusion, G = roughness,
    B = metallic) is generated around your data. Its size is picked from the
    payload: 128, 256 or 512 px. Big payloads are split over several PNGs.

REVEAL
 1. Choose the PNG (or all PNGs of a split message).
 2. Enter the key and click "Reveal".

Generator
 • Noise — "gradient" (Perlin-style, default) or "value" noise.
 • Preset — Standard is the generator of the paper. Smooth / Detailed
   change how strong the fine detail of each layer is (EXPERIMENTAL:
   own calibrated capacity; not covered by the paper's steganalysis).
   The receiver needs nothing extra: Reveal finds the preset itself.
 • Metallic layer — carries no message, so it can be styled freely
   (coverage, edges, octaves, scale, strength, seed). "From key" keeps
   the public generator's look; custom styles are visibly different
   to anyone checking the metallic channel.
 • New variation — same message and key, a different-looking texture.
   Nothing is written until you click Save….

Options
 • Robust tier — smaller capacity (~155 B at 256 px, ~730 B at 512 px) but the
   message survives BC7/BC1 compression, JPEG, added noise and mild resizing.

TESTS (menu)
 Test suite… (Ctrl+T) lists 9 tests: round-trip, capacity, cover scaling,
 payload types, wrong-key rejection, tamper detection, key derivation,
 robustness to attacks and a cover-vs-stego statistics check. Tick the
 tests to include, adjust each test's settings, then Run this test /
 Run selected / Run all. Stop ends after the current step. Export report
 saves the results as text or JSON. Preset "quick" uses fewer trials.

Important
 • Keep the PNG lossless. Converting to JPEG, resizing or editing destroys a
   standard-tier message — the app then refuses to reveal it; it never returns
   wrong data.
 • A wrong key is rejected. With a wrong key, Reveal can take up to ~30 s because
   every recovery hypothesis is tried.
"""

ABOUT_TEXT = f"""{APP_NAME}  v{APP_VERSION}

Desktop front-end for the CA-HBRE / GLC research prototype
(Generative Latent Coding in procedural PBR ORM textures).

Key → scrypt (N=2^16, 64 MiB) → HMAC-SHA256 subkeys.
Payload: AES-256-GCM (random nonce) → Reed–Solomon → keyed
whitening/interleave → lattice values of fBm noise octaves → PNG.

Research prototype for an undergraduate project — not audited
security software. Use only lossless PNG."""


class App(tk.Tk):
    PAD = 10

    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME}")
        fit_window(self, 900, 660, 780, 580)
        self._jobs: queue.Queue = queue.Queue()
        self._busy = False
        self._preview_img = None
        self._hide_file: str | None = None
        self._reveal_files: list[str] = []
        self._result: tuple[str, bytes] | None = None
        self._plan_after = None
        self._pack_cache: dict = {}

        self._style()
        self._menu()
        self._layout()
        self.after(100, self._poll)
        self._update_plan()

    # ---------------------------------------------------------------- look
    def _style(self):
        st = ttk.Style(self)
        for theme in ("vista", "winnative", "clam"):
            if theme in st.theme_names():
                st.theme_use(theme)
                break
        base = ("Segoe UI", 10) if sys.platform == "win32" else ("TkDefaultFont", 10)
        self.option_add("*Font", base)
        st.configure("Title.TLabel", font=(base[0], 15, "bold"))
        st.configure("Sub.TLabel", foreground="#555")
        st.configure("Plan.TLabel", font=(base[0], 10, "bold"))
        st.configure("Accent.TButton", font=(base[0], 10, "bold"), padding=(14, 6))
        st.configure("Status.TLabel", padding=(8, 3))
        try:
            icon = os.path.join(BASE_DIR, "assets", "app.png")
            if os.path.exists(icon):
                self.iconphoto(True, tk.PhotoImage(file=icon))
        except tk.TclError:
            pass

    def _menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=False)
        f.add_command(label="Hide…", accelerator="Ctrl+1", command=lambda: self.nb.select(0))
        f.add_command(label="Reveal…", accelerator="Ctrl+2", command=lambda: self.nb.select(1))
        f.add_separator()
        f.add_command(label="Open texture to reveal…", accelerator="Ctrl+O", command=self._pick_reveal)
        f.add_separator()
        f.add_command(label="Exit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        e = tk.Menu(m, tearoff=False)
        e.add_command(label="Load example message", command=self._example)
        e.add_command(label="Clear", command=self._clear)
        m.add_cascade(label="Edit", menu=e)
        t = tk.Menu(m, tearoff=False)
        t.add_command(label="Test suite…", accelerator="Ctrl+T", command=self._open_tests)
        t.add_command(label="Run all tests (quick)", command=lambda: self._open_tests(run="all", preset="quick"))
        t.add_command(label="Run all tests (full)", command=lambda: self._open_tests(run="all", preset="full"))
        t.add_separator()
        for tc in app_tests.REGISTRY.values():
            t.add_command(label=f"Run: {tc.name}", command=lambda i=tc.id: self._open_tests(run=i))
        m.add_cascade(label="Tests", menu=t)
        self.bind_all("<Control-t>", lambda _e: self._open_tests())
        h = tk.Menu(m, tearoff=False)
        h.add_command(label="How it works", accelerator="F1", command=lambda: self._info("How it works", HELP_TEXT))
        h.add_command(label="Project page", command=lambda: webbrowser.open(REPO_URL))
        h.add_separator()
        h.add_command(label="About", command=lambda: self._info("About", ABOUT_TEXT))
        m.add_cascade(label="Help", menu=h)
        self.config(menu=m)
        self.bind_all("<Control-Key-1>", lambda _e: self.nb.select(0))
        self.bind_all("<Control-Key-2>", lambda _e: self.nb.select(1))
        self.bind_all("<Control-o>", lambda _e: self._pick_reveal())
        self.bind_all("<F1>", lambda _e: self._info("How it works", HELP_TEXT))

    def _layout(self):
        P = self.PAD
        head = ttk.Frame(self, padding=(P * 2, P * 1.5, P * 2, 0))
        head.pack(fill="x")
        ttk.Label(head, text=APP_NAME, style="Title.TLabel").pack(anchor="w")
        ttk.Label(head, text="Hide a message or file inside a generated PBR texture. Share the PNG and the key.",
                  style="Sub.TLabel").pack(anchor="w")

        bar = ttk.Frame(self)                      # packed before the notebook so it can never be squeezed out
        bar.pack(fill="x", side="bottom")
        ttk.Separator(bar).pack(fill="x")
        inner = ttk.Frame(bar)
        inner.pack(fill="x")
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(inner, textvariable=self.status, style="Status.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(inner, mode="determinate", length=140, value=0)
        self.progress.pack(side="right", padx=8, pady=3)

        self.nb = ttk.Notebook(self, padding=(P * 2, P, P * 2, 0))
        self.nb.pack(fill="both", expand=True)
        self.nb.add(self._hide_tab(), text="  Hide  ")
        self.nb.add(self._reveal_tab(), text="  Reveal  ")

    # ---------------------------------------------------------------- hide tab
    def _key_row(self, parent, var: tk.StringVar, row: int, generator: bool = False):
        ttk.Label(parent, text="Key").grid(row=row, column=0, sticky="w", pady=4, padx=(0, 8))
        ent = ttk.Entry(parent, textvariable=var, show="•", width=40)
        ent.grid(row=row, column=1, sticky="we", pady=4)
        show = tk.BooleanVar(value=False)
        side = ttk.Frame(parent)
        side.grid(row=row, column=2, padx=(8, 0), sticky="w")
        ttk.Checkbutton(side, text="Show", variable=show,
                        command=lambda: ent.configure(show="" if show.get() else "•")).pack(side="left")
        if generator:
            def gen():
                var.set(new_key())
                show.set(True)
                ent.configure(show="")
                self.status.set("Generated a strong random key — copy it and send it to the receiver separately.")
            ttk.Button(side, text="Generate", width=9, command=gen).pack(side="left", padx=(6, 0))
            hint = tk.StringVar(value="")
            ttk.Label(parent, textvariable=hint, style="Sub.TLabel").grid(row=row + 1, column=1, columnspan=2, sticky="w")

            def upd(*_):
                k = var.get()
                if not k:
                    return hint.set("Use a long passphrase or click Generate. Send the key by a different channel than the PNG.")
                b = key_bits(k)
                label = "weak" if b < MIN_KEY_BITS else "fair" if b < 80 else "strong"
                hint.set(f"Key strength: {label} (~{b:.0f} bits)")
            var.trace_add("write", upd)
            upd()
        return ent

    def _hide_tab(self):
        P = self.PAD
        tab = ttk.Frame(self.nb, padding=P)
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2, minsize=int(330 * dpi_scale(self)))
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, P))
        left.columnconfigure(1, weight=1)
        left.rowconfigure(2, weight=1)

        self.src = tk.StringVar(value="text")
        srcf = ttk.Frame(left)
        srcf.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        ttk.Label(srcf, text="Payload").pack(side="left", padx=(0, 12))
        ttk.Radiobutton(srcf, text="Message", value="text", variable=self.src, command=self._src_changed).pack(side="left")
        ttk.Radiobutton(srcf, text="File", value="file", variable=self.src, command=self._src_changed).pack(side="left", padx=8)

        self.file_row = ttk.Frame(left)
        self.file_row.grid(row=1, column=0, columnspan=3, sticky="we")
        self.file_row.columnconfigure(0, weight=1)
        self.file_var = tk.StringVar(value="No file chosen")
        ttk.Label(self.file_row, textvariable=self.file_var, relief="groove", padding=(6, 3)).grid(row=0, column=0, sticky="we")
        ttk.Button(self.file_row, text="Choose file…", command=self._pick_hide_file).grid(row=0, column=1, padx=(8, 0))

        self.msg = tk.Text(left, height=8, wrap="word", undo=True, relief="solid", borderwidth=1, padx=6, pady=6)
        self.msg.grid(row=2, column=0, columnspan=3, sticky="nsew", pady=(2, 8))
        self.msg.bind("<<Modified>>", self._msg_modified)

        self.hide_key = tk.StringVar()
        self._key_row(left, self.hide_key, 3, generator=True)   # uses rows 3 and 4

        gen = ttk.LabelFrame(left, text="Generator", padding=(P, 6))
        gen.grid(row=5, column=0, columnspan=3, sticky="we", pady=(6, 0))
        r0 = ttk.Frame(gen)
        r0.pack(fill="x")
        ttk.Label(r0, text="Noise").pack(side="left")
        self.basis = tk.StringVar(value=glc.DEFAULT_BASIS)          # the noise family; the preset is chosen separately
        self.basis_cb = ttk.Combobox(r0, textvariable=self.basis, values=BASES, state="readonly", width=9)
        self.basis_cb.pack(side="left", padx=(6, 14))
        self.basis_cb.bind("<<ComboboxSelected>>", lambda _e: self._noise_changed())
        ttk.Label(r0, text="Preset").pack(side="left")
        self.preset = tk.StringVar(value=preset_label("standard"))
        self.preset_cb = ttk.Combobox(r0, textvariable=self.preset, state="readonly", width=34)
        self.preset_cb.pack(side="left", padx=(6, 0))
        self.preset_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_plan())
        r1 = ttk.Frame(gen)
        r1.pack(fill="x", pady=(6, 0))
        self.robust = tk.BooleanVar(value=False)
        ttk.Checkbutton(r1, text="Robust tier (survives compression / JPEG)", variable=self.robust,
                        command=self._robust_changed).pack(side="left")
        r2 = ttk.Frame(gen)
        r2.pack(fill="x", pady=(6, 0))
        ttk.Label(r2, text="Metallic layer").pack(side="left")
        self.metal_mode = tk.StringVar(value="key")
        ttk.Radiobutton(r2, text="From key", value="key", variable=self.metal_mode,
                        command=self._metal_changed).pack(side="left", padx=(8, 0))
        ttk.Radiobutton(r2, text="Custom", value="custom", variable=self.metal_mode,
                        command=self._metal_changed).pack(side="left", padx=(8, 0))
        self.metal_btn = ttk.Button(r2, text="Edit…", width=7, command=self._edit_metallic)
        self.metal_btn.pack(side="left", padx=(8, 0))
        self.metal_style = MetallicStyle()
        self.metal_desc = tk.StringVar(value="")
        desc = ttk.Label(gen, textvariable=self.metal_desc, style="Sub.TLabel", justify="left")
        desc.pack(anchor="w", fill="x", pady=(2, 0))
        gen.bind("<Configure>", lambda e: desc.configure(wraplength=max(200, e.width - 30)))   # wrap to the panel width

        planf = ttk.LabelFrame(left, text="Generated cover", padding=(P, 6))
        planf.grid(row=6, column=0, columnspan=3, sticky="we", pady=(P, 0))
        self.plan_var = tk.StringVar(value="—")
        self.plan_detail = tk.StringVar(value="")
        ttk.Label(planf, textvariable=self.plan_var, style="Plan.TLabel").pack(anchor="w")
        ttk.Label(planf, textvariable=self.plan_detail, style="Sub.TLabel").pack(anchor="w")

        self.hide_btn = ttk.Button(left, text="Generate", style="Accent.TButton", command=self._do_hide)
        self.hide_btn.grid(row=7, column=0, columnspan=3, sticky="e", pady=(P, 0))

        right = ttk.LabelFrame(tab, text="Preview", padding=P)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        bar = ttk.Frame(right)
        bar.grid(row=0, column=0, sticky="we", pady=(0, 6))
        ttk.Label(bar, text="View").pack(side="left")
        self.view = tk.StringVar(value=VIEWS[0])
        cb = ttk.Combobox(bar, textvariable=self.view, values=VIEWS, state="readonly", width=15)
        cb.pack(side="left", padx=(6, 10))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._show_preview())
        ttk.Label(bar, text="Zoom").pack(side="left")
        self.zoom = tk.StringVar(value="Fit")
        cb = ttk.Combobox(bar, textvariable=self.zoom, values=("Fit", "1×", "2×"), state="readonly", width=5)
        cb.pack(side="left", padx=(6, 0))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._show_preview())
        self.preview = ttk.Label(right, text="Click Generate to create\nthe texture. Nothing is saved\nuntil you click Save…",
                                 anchor="center", justify="center", style="Sub.TLabel")
        self.preview.grid(row=1, column=0, sticky="nsew")
        self.preview_cap = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.preview_cap, style="Sub.TLabel", justify="center").grid(row=2, column=0, pady=(6, 0))
        btns = ttk.Frame(right)
        btns.grid(row=3, column=0, pady=(6, 0))
        btns2 = ttk.Frame(right)
        btns2.grid(row=4, column=0, pady=(4, 0))
        self.variation_btn = ttk.Button(btns, text="New variation", command=self._do_hide, state="disabled")
        self.variation_btn.pack(side="left", padx=3)
        self.save_tex_btn = ttk.Button(btns, text="Save…", style="Accent.TButton", command=self._save_textures, state="disabled")
        self.save_tex_btn.pack(side="left", padx=3)
        self.open_folder_btn = ttk.Button(btns2, text="Open folder", command=self._open_out_folder, state="disabled")
        self.open_folder_btn.pack()
        self._last_out: str | None = None
        self._generated: dict | None = None

        self._noise_changed()
        self._metal_changed()
        self._src_changed()
        return tab

    # ---------------------------------------------------------------- reveal tab
    def _reveal_tab(self):
        P = self.PAD
        tab = ttk.Frame(self.nb, padding=P)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(4, weight=1)

        ttk.Label(tab, text="Texture").grid(row=0, column=0, sticky="w", pady=4)
        self.rev_var = tk.StringVar(value="No texture chosen")
        ttk.Label(tab, textvariable=self.rev_var, relief="groove", padding=(6, 3)).grid(row=0, column=1, sticky="we", pady=4)
        ttk.Button(tab, text="Choose PNG(s)…", command=self._pick_reveal).grid(row=0, column=2, padx=(8, 0))

        self.rev_key = tk.StringVar()
        self._key_row(tab, self.rev_key, 1)

        self.rev_btn = ttk.Button(tab, text="Reveal", style="Accent.TButton", command=self._do_reveal)
        self.rev_btn.grid(row=2, column=0, columnspan=3, sticky="e", pady=(P, P))

        ttk.Label(tab, text="Result").grid(row=3, column=0, sticky="w")
        self.rev_info = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.rev_info, style="Sub.TLabel").grid(row=3, column=1, columnspan=2, sticky="w")
        self.out = tk.Text(tab, height=10, wrap="word", relief="solid", borderwidth=1, padx=6, pady=6, state="disabled")
        self.out.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=(4, 8))

        btns = ttk.Frame(tab)
        btns.grid(row=5, column=0, columnspan=3, sticky="e")
        self.copy_btn = ttk.Button(btns, text="Copy text", command=self._copy, state="disabled")
        self.copy_btn.pack(side="left", padx=(0, 8))
        self.save_btn = ttk.Button(btns, text="Save…", command=self._save_result, state="disabled")
        self.save_btn.pack(side="left")
        return tab

    # ---------------------------------------------------------------- hide actions
    def _src_changed(self):
        if self.src.get() == "text":
            self.file_row.grid_remove()
            self.msg.configure(state="normal", background="white")
        else:
            self.file_row.grid()
            self.msg.configure(state="disabled", background="#f2f2f2")
        self._update_plan()

    def _robust_changed(self):
        if self.robust.get():                    # the robust tier exists only for the standard gradient generator
            self.basis.set("gradient")
            self.preset.set(preset_label("standard"))
            self.basis_cb.configure(state="disabled")
            self.preset_cb.configure(state="disabled")
        else:
            self.basis_cb.configure(state="readonly")
            self.preset_cb.configure(state="readonly")
            self._noise_changed()
        self._update_plan()

    def _noise_changed(self):
        """Offer only the presets calibrated for the chosen noise family."""
        noise = self.basis.get()
        labels = [preset_label(p) for p in glc.PRESET_IDS if glc.join_basis(noise, p) in glc.available_bases()]
        self.preset_cb.configure(values=labels)
        if self.preset.get() not in labels:
            self.preset.set(labels[0])
        self._update_plan()

    def _current_basis(self) -> str:
        b = glc.join_basis(self.basis.get(), preset_id(self.preset.get()))
        return b if b in glc.available_bases() else self.basis.get()

    def _metal_changed(self):
        custom = self.metal_mode.get() == "custom"
        self.metal_btn.configure(state="normal" if custom else "disabled")
        s = self.metal_style
        if custom:
            seed = "random seed each time" if s.seed is None else f"seed {s.seed}"
            self.metal_desc.set(f"Custom: {round(100 * s.coverage)}% metal, {s.octaves} octaves, scale {s.scale}, "
                                f"strength {s.strength:g}, {seed}. Carries no message; differs from the default generator.")
        else:
            self.metal_desc.set("Metallic carries no message. Default: drawn from the key, like the public generator.")

    def _edit_metallic(self):
        dlg = MetallicDialog(self, self.metal_style)
        self.wait_window(dlg)
        if dlg.result is not None:
            self.metal_style = dlg.result
            self._metal_changed()

    def _msg_modified(self, _e=None):
        if self.msg.edit_modified():
            self.msg.edit_modified(False)
            if self._plan_after:
                self.after_cancel(self._plan_after)
            self._plan_after = self.after(350, self._update_plan)

    def _pick_hide_file(self):
        p = filedialog.askopenfilename(title="Choose a file to hide")
        if not p:
            return
        size = os.path.getsize(p)
        if size > MAX_INPUT_FILE:
            return messagebox.showwarning(APP_NAME, f"{os.path.basename(p)} is {human(size)}. "
                                                    f"Files over {human(MAX_INPUT_FILE)} are not supported.")
        self._hide_file = p
        self.file_var.set(f"{os.path.basename(p)}   ({human(size)})")
        self._update_plan()

    def _file_sig(self):
        st = os.stat(self._hide_file)
        return (self._hide_file, st.st_size, st.st_mtime_ns)

    def _payload(self) -> tuple[bytes, str]:
        if self.src.get() == "text":
            return self.msg.get("1.0", "end-1c").encode("utf-8"), ""
        if not self._hide_file:
            return b"", ""
        if os.path.getsize(self._hide_file) > MAX_INPUT_FILE:
            raise OSError(f"file is larger than {human(MAX_INPUT_FILE)}")
        with open(self._hide_file, "rb") as fh:
            return fh.read(), safe_filename(os.path.basename(self._hide_file), "file.bin")

    def _packed_len(self, data: bytes, name: str) -> int:
        """Packed (compressed) length; cached per file so the plan doesn't re-compress on every refresh."""
        if self.src.get() == "file" and self._hide_file:
            sig = self._file_sig()
            if self._pack_cache.get("sig") != sig:
                self._pack_cache = {"sig": sig, "len": len(glc.pack_container(data, name))}
            return self._pack_cache["len"]
        return len(glc.pack_container(data, name))

    def _update_plan(self):
        self._plan_after = None
        try:
            data, name = self._payload()
        except OSError as exc:
            self.plan_var.set("Cannot read file")
            self.plan_detail.set(str(exc))
            return
        if not data:
            self.plan_var.set("—")
            self.plan_detail.set("Type a message or choose a file to see the cover size.")
            return
        basis = self._current_basis()
        p = plan_for(data, name, basis, self.robust.get(), self._packed_len(data, name))
        if not p["ok"]:
            self.plan_var.set("Payload too large")
            self.plan_detail.set(p["note"])
            return
        covers = f"{p['covers']} PNGs" if p["covers"] > 1 else "1 PNG"
        tier = "robust" if self.robust.get() else "standard"
        self.plan_var.set(f"{p['size']} × {p['size']} px   ·   {covers}")
        used = min(100, round(100 * p["container"] / max(1, p["capacity"] * max(1, p["covers"]))))
        self.plan_detail.set(f"Payload {human(len(data))} → {human(p['container'])} packed  ·  "
                             f"{tier} tier, {describe_basis(basis)}  ·  {used}% of capacity")

    def _do_hide(self):
        if self._busy:
            return
        try:
            data, name = self._payload()
        except OSError as exc:
            return messagebox.showerror(APP_NAME, f"Cannot read the file:\n{exc}")
        key = self.hide_key.get()
        if not data:
            return messagebox.showwarning(APP_NAME, "Type a message or choose a file first.")
        if not key:
            return messagebox.showwarning(APP_NAME, "Enter a key. The receiver will need the same key.")
        if key_bits(key) < MIN_KEY_BITS and not messagebox.askyesno(
                APP_NAME, "This key is weak and could be guessed offline.\n\n"
                          "Use it anyway? (Choose No and click Generate for a strong key.)", icon="warning"):
            return
        basis, robust = self._current_basis(), self.robust.get()
        p = plan_for(data, name, basis, robust, self._packed_len(data, name))
        if not p["ok"]:
            return messagebox.showwarning(APP_NAME, p["note"])
        style = self.metal_style if self.metal_mode.get() == "custom" else None

        def job():
            pngs = hide(data, name, key, basis, robust)
            if style is not None:
                pngs = [restyle_png(png, style) for png in pngs]
            return dict(pngs=pngs, name=name, basis=basis, robust=robust, custom_metal=style is not None)

        self._run(job, self._hide_done, f"Generating {p['size']} px texture…")

    def _hide_done(self, res):
        self._generated = res
        self.variation_btn.configure(state="normal")
        self.save_tex_btn.configure(state="normal")
        self._show_preview()
        n = len(res["pngs"])
        self.status.set(f"Generated {n} texture{'s' if n > 1 else ''} ({describe_basis(res['basis'])}). "
                        "Click Save… to keep it, or New variation for another look.")

    def _show_preview(self):
        if not self._generated:
            return
        pngs = self._generated["pngs"]
        img = Image.open(io.BytesIO(pngs[0])).convert("RGB")
        view = self.view.get()
        if view != VIEWS[0]:
            img = img.getchannel("RGB".index(view[-2]))          # "Occlusion (R)" -> R
        w = img.width
        zoom = self.zoom.get()
        if zoom == "Fit":
            box = max(200, min(self.preview.winfo_width(), self.preview.winfo_height()) - 8)
            f = box / w
        else:
            f = 1.0 if zoom == "1×" else 2.0
        size = max(16, int(w * f))
        img = img.resize((size, size), Image.NEAREST if f >= 1 else Image.LANCZOS)
        self._preview_img = ImageTk.PhotoImage(img)
        self.preview.configure(image=self._preview_img, text="")
        total = sum(len(p) for p in pngs)
        more = f"  ·  part 1 of {len(pngs)}" if len(pngs) > 1 else ""
        metal = "  ·  custom metallic" if self._generated["custom_metal"] else ""
        self.preview_cap.set(f"{w} × {w} px  ·  {human(total)}{more}\n{describe_basis(self._generated['basis'])}"
                             f"{', robust tier' if self._generated['robust'] else ''}{metal}  ·  not saved yet")

    def _save_textures(self):
        if not self._generated:
            return
        pngs, name = self._generated["pngs"], self._generated["name"]
        default = (os.path.splitext(name)[0] + "_orm.png") if name else "texture_orm.png"
        path = filedialog.asksaveasfilename(title="Save texture as", defaultextension=".png",
                                            initialfile=default, filetypes=[("PNG image", "*.png")])
        if not path:
            return
        paths = output_paths(path, len(pngs))
        if len(paths) > 1:      # the dialog only asked about the base name; check the numbered parts too
            clash = [q for q in paths if os.path.exists(q)]
            if clash and not messagebox.askyesno(APP_NAME, f"{len(clash)} file(s) like {os.path.basename(clash[0])} "
                                                            "already exist and will be replaced. Continue?"):
                return
        try:
            for pth, png in zip(paths, pngs):
                atomic_write(pth, png)
        except OSError as exc:
            return messagebox.showerror(APP_NAME, f"Could not save:\n{exc}")
        self._last_out = paths[0]
        self.open_folder_btn.configure(state="normal")
        self.preview_cap.set(self.preview_cap.get().replace("not saved yet", f"saved: {os.path.basename(paths[0])}"))
        self.status.set(f"Saved {len(paths)} texture(s) to {os.path.dirname(paths[0])}")

    def _open_out_folder(self):
        if not self._last_out:
            return
        folder = os.path.dirname(self._last_out)
        if sys.platform == "win32":
            os.startfile(folder)  # noqa: S606 — opens Explorer on the user's own output folder
        else:
            webbrowser.open(f"file://{folder}")

    # ---------------------------------------------------------------- reveal actions
    def _pick_reveal(self):
        ps = filedialog.askopenfilenames(title="Choose texture PNG(s)", filetypes=[("PNG image", "*.png"), ("All files", "*.*")])
        if ps:
            self._reveal_files = list(ps)
            self.nb.select(1)
            first = os.path.basename(ps[0])
            self.rev_var.set(first if len(ps) == 1 else f"{first}  (+{len(ps) - 1} more)")

    def _do_reveal(self):
        if self._busy:
            return
        if not self._reveal_files:
            return messagebox.showwarning(APP_NAME, "Choose the texture PNG(s) first.")
        key = self.rev_key.get()
        if not key:
            return messagebox.showwarning(APP_NAME, "Enter the key.")
        files = list(self._reveal_files)
        try:
            for f in files:
                check_texture_file(f)
        except (OSError, ValueError) as exc:
            return messagebox.showerror(APP_NAME, str(exc))

        def job():
            pngs = []
            for f in files:
                with open(f, "rb") as fh:
                    pngs.append(fh.read())
            return reveal(pngs, key)

        self._set_out("")
        self.rev_info.set("")
        self._result = None
        self.copy_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self._run(job, self._reveal_done, "Revealing… (a wrong key can take up to ~30 s)")

    def _reveal_done(self, res):
        name, data, basis = res
        self._result = (name, data)
        text = as_text(name, data)
        self.save_btn.configure(state="normal")
        if text is not None:
            self._set_out(text)
            self.copy_btn.configure(state="normal")
            self.rev_info.set(f"Message, {human(len(data))}  ·  {describe_basis(basis)}")
        else:
            self._set_out(f"Recovered file: {name or '(unnamed)'}\nSize: {human(len(data))}\n\nClick “Save…” to store it.")
            self.rev_info.set(f"File, {human(len(data))}  ·  {describe_basis(basis)}")
        self.status.set("Revealed successfully.")

    def _set_out(self, text: str):
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        self.out.insert("1.0", text)
        self.out.configure(state="disabled")

    def _copy(self):
        if self._result:
            self.clipboard_clear()
            self.clipboard_append(as_text(*self._result) or "")
            self.status.set("Copied to clipboard.")

    def _save_result(self):
        if not self._result:
            return
        name, data = self._result
        init = safe_filename(name, "revealed.bin") if name else "revealed_message.txt"
        p = filedialog.asksaveasfilename(title="Save revealed data", initialfile=init)
        if p:
            try:
                atomic_write(p, data)
            except OSError as exc:
                return messagebox.showerror(APP_NAME, f"Could not save:\n{exc}")
            self.status.set(f"Saved {human(len(data))} to {p}")

    # ---------------------------------------------------------------- tests
    def _open_tests(self, run: str | None = None, preset: str | None = None):
        win = getattr(self, "_tests_win", None)
        if win is None or not win.winfo_exists():
            win = self._tests_win = TestSuiteWindow(self)
        win.deiconify()
        win.lift()
        win.focus_set()
        if preset:
            win.apply_preset(preset)
        if run == "all":
            win.run_ids(list(app_tests.REGISTRY))
        elif run:
            win.focus_test(run)
            win.run_ids([run])

    # ---------------------------------------------------------------- misc
    def _example(self):
        self.nb.select(0)
        self.src.set("text")
        self._src_changed()
        self.msg.delete("1.0", "end")
        self.msg.insert("1.0", "Hello! This message is hidden inside a procedurally generated ORM texture.")
        self.hide_key.set("demo-key")
        self._update_plan()
        self.status.set("Example loaded — key is 'demo-key'. Click Generate texture.")

    def _clear(self):
        self.msg.delete("1.0", "end")
        self._hide_file = None
        self.file_var.set("No file chosen")
        self.hide_key.set("")
        self.rev_key.set("")
        self._reveal_files = []
        self.rev_var.set("No texture chosen")
        self._set_out("")
        self.rev_info.set("")
        self._update_plan()
        self.status.set("Cleared.")

    def _info(self, title: str, text: str):
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        win.resizable(False, False)
        frm = ttk.Frame(win, padding=16)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=text, justify="left").pack(anchor="w")
        ttk.Button(frm, text="Close", command=win.destroy).pack(anchor="e", pady=(12, 0))
        win.bind("<Escape>", lambda _e: win.destroy())
        win.grab_set()

    # ---------------------------------------------------------------- worker thread
    def _run(self, job, done, msg: str):
        self._busy = True
        self.status.set(msg)
        self.progress.configure(mode="indeterminate"); self.progress.start(12)
        for b in (self.hide_btn, self.rev_btn, self.variation_btn):
            b.configure(state="disabled")

        def worker():
            try:
                self._jobs.put((done, job(), None))
            except Exception as exc:  # noqa: BLE001 — surfaced to the user below
                self._jobs.put((done, None, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                done, res, exc = self._jobs.get_nowait()
                self._busy = False
                self.progress.stop(); self.progress.configure(mode="determinate", value=0)
                for b in (self.hide_btn, self.rev_btn, self.variation_btn):
                    b.configure(state="normal")
                if exc is None:
                    done(res)
                elif isinstance(exc, InvalidTag):
                    self.status.set("Could not reveal.")
                    messagebox.showerror(APP_NAME, "Wrong key, or the texture was changed after it was created\n"
                                                   "(e.g. converted to JPEG, resized or edited).")
                else:
                    self.status.set("Error.")
                    messagebox.showerror(APP_NAME, str(exc) or type(exc).__name__)
        except queue.Empty:
            pass
        self.after(100, self._poll)


class MetallicDialog(tk.Toplevel):
    """Controls for the metallic (B) layer. It carries no message, so any setting decodes; see orm_hbre/metallic.py."""
    FIELDS = [  # name, label, lo, hi, step, kind
        ("coverage", "Metal coverage", 0.0, 1.0, 0.01, float),
        ("edge_softness", "Edge softness", 0.005, 0.2, 0.005, float),
        ("octaves", "Octaves", 1, 8, 1, int),
        ("scale", "Scale (patch frequency)", 2, 32, 1, int),
        ("persistence", "Persistence (detail falloff)", 0.1, 0.95, 0.05, float),
        ("micro_noise", "Micro noise", 0.0, 0.2, 0.005, float),
        ("strength", "Strength (metal value)", 0.0, 1.0, 0.05, float),
    ]

    def __init__(self, app, style: MetallicStyle):
        super().__init__(app)
        self.title("Metallic layer")
        self.transient(app)
        self.resizable(False, False)
        self.result: MetallicStyle | None = None
        self._img = None
        self._after = None
        self.vars: dict = {}
        P = 12
        frm = ttk.Frame(self, padding=P)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="The metallic channel carries no message: every setting here still decodes.\n"
                            "Custom settings differ from the public generator, which a warden inspecting\n"
                            "the metallic statistics could notice. A fixed seed makes textures linkable.",
                  style="Sub.TLabel", justify="left").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        for i, (name, label, lo, hi, step, kind) in enumerate(self.FIELDS, start=1):
            ttk.Label(frm, text=label).grid(row=i, column=0, sticky="w", pady=2)
            var = tk.DoubleVar(value=getattr(style, name))
            val = tk.StringVar()
            sc = ttk.Scale(frm, from_=lo, to=hi, variable=var, length=int(220 * dpi_scale(self)),
                           command=lambda _v, n=name, k=kind, s=step: self._changed(n, k, s))
            sc.grid(row=i, column=1, padx=8, pady=2)
            ttk.Label(frm, textvariable=val, width=6).grid(row=i, column=2, sticky="w")
            self.vars[name] = (var, val, kind, step)
            self._fmt(name)
        r = len(self.FIELDS) + 1
        ttk.Label(frm, text="Seed").grid(row=r, column=0, sticky="w", pady=(8, 2))
        sf = ttk.Frame(frm)
        sf.grid(row=r, column=1, columnspan=2, sticky="w", pady=(8, 2), padx=8)
        self.rand_seed = tk.BooleanVar(value=style.seed is None)
        self.seed = tk.StringVar(value="" if style.seed is None else str(style.seed))
        ttk.Checkbutton(sf, text="Random each time", variable=self.rand_seed, command=self._seed_mode).pack(side="left")
        self.seed_ent = ttk.Entry(sf, textvariable=self.seed, width=12)
        self.seed_ent.pack(side="left", padx=(10, 4))
        ttk.Button(sf, text="Roll", width=5, command=lambda: self.seed.set(str(secrets.randbelow(2 ** 31)))).pack(side="left")
        self.seed.trace_add("write", lambda *_a: self._schedule())
        self.prev = ttk.Label(frm)
        self.prev.grid(row=1, column=3, rowspan=r, padx=(P, 0), sticky="n")
        ttk.Label(frm, text="Preview (128 px)", style="Sub.TLabel").grid(row=r, column=3, sticky="n")
        bb = ttk.Frame(frm)
        bb.grid(row=r + 1, column=0, columnspan=4, sticky="e", pady=(12, 0))
        ttk.Button(bb, text="Reset to default", command=self._reset).pack(side="left", padx=4)
        ttk.Button(bb, text="Cancel", command=self.destroy).pack(side="left", padx=4)
        ttk.Button(bb, text="OK", style="Accent.TButton", command=self._ok).pack(side="left", padx=4)
        self.bind("<Escape>", lambda _e: self.destroy())
        self._seed_mode()
        self._render()
        self.grab_set()

    def _fmt(self, name):
        var, val, kind, step = self.vars[name]
        x = round(var.get() / step) * step
        val.set(str(int(round(x))) if kind is int else (f"{x:.0%}" if name == "coverage" else f"{x:.3g}"))

    def _changed(self, name, kind, step):
        self._fmt(name)
        self._schedule()

    def _schedule(self):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(120, self._render)

    def _seed_mode(self):
        self.seed_ent.configure(state="disabled" if self.rand_seed.get() else "normal")
        if not self.rand_seed.get() and not self.seed.get():
            self.seed.set(str(secrets.randbelow(2 ** 31)))
        self._schedule()

    def style(self) -> MetallicStyle:
        kw = {}
        for name, (var, _val, kind, step) in self.vars.items():
            x = round(var.get() / step) * step
            kw[name] = int(round(x)) if kind is int else round(x, 4)
        seed = None if self.rand_seed.get() else int(self.seed.get())
        return MetallicStyle(seed=seed, **kw).validate()

    def _render(self):
        self._after = None
        try:
            st = self.style()
        except (ValueError, TypeError):
            return
        m = to_u8(metallic_layer(128, st, st.seed if st.seed is not None else 1))
        self._img = ImageTk.PhotoImage(Image.fromarray(m).resize((int(160 * dpi_scale(self)),) * 2, Image.NEAREST))
        self.prev.configure(image=self._img)

    def _reset(self):
        d = MetallicStyle()
        for name, (var, *_rest) in self.vars.items():
            var.set(getattr(d, name))
            self._fmt(name)
        self.rand_seed.set(True)
        self._seed_mode()

    def _ok(self):
        try:
            self.result = self.style()
        except (ValueError, TypeError) as exc:
            return messagebox.showerror(APP_NAME, f"Invalid setting: {exc}", parent=self)
        self.destroy()


class TestSuiteWindow(tk.Toplevel):
    """Tests menu: pick tests, adjust their settings, run one / selected / all, watch the log, export a report."""
    CHECK, UNCHECK = "☑", "☐"
    COLORS = {"PASS": "#1a7f37", "FAIL": "#cf222e", "ERROR": "#bc4c00", "SKIP": "#6e7781",
              "CANCELLED": "#6e7781", "RUNNING": "#0969da", "QUEUED": "#6e7781"}

    def __init__(self, app: "App"):
        super().__init__(app)
        self.app = app
        self.title(f"{APP_NAME} — Test suite")
        fit_window(self, 1100, 760, 900, 600)
        self.values = {tid: tc.defaults() for tid, tc in app_tests.REGISTRY.items()}
        self.checked = {tid: True for tid in app_tests.REGISTRY}
        self.results: dict[str, app_tests.Result] = {}
        self.current: str | None = None
        self._q: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._running = False
        self._form_vars: dict = {}
        self._build()
        self.focus_test(next(iter(app_tests.REGISTRY)))
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._after = self.after(100, self._poll)

    # ------------------------------------------------------------ layout
    def _build(self):
        P = 10
        pw = ttk.PanedWindow(self, orient="horizontal")       # packed at the end, after the button bar

        left = ttk.Frame(pw, padding=(0, 0, P, 0))
        pw.add(left, weight=1)
        ttk.Label(left, text="Tests  (click ☐ to include)", style="Plan.TLabel").pack(anchor="w")
        self.tree = ttk.Treeview(left, columns=("run",), show="tree headings", selectmode="browse", height=16)
        self.tree.heading("#0", text="Test")
        self.tree.heading("run", text="Run")
        self.tree.column("#0", width=230)
        self.tree.column("run", width=44, anchor="center", stretch=False)
        self.tree.pack(fill="both", expand=True, pady=(4, 4))
        cats: dict[str, str] = {}
        for tc in app_tests.REGISTRY.values():
            if tc.category not in cats:
                cats[tc.category] = self.tree.insert("", "end", text=tc.category, open=True, values=(self.CHECK,))
            self.tree.insert(cats[tc.category], "end", iid=tc.id, text=tc.name, values=(self.CHECK,))
        self.tree.bind("<Button-1>", self._tree_click)
        self.tree.bind("<<TreeviewSelect>>", self._tree_select)
        row = ttk.Frame(left)
        row.pack(fill="x")
        ttk.Button(row, text="All", width=6, command=lambda: self._check_all(True)).pack(side="left")
        ttk.Button(row, text="None", width=6, command=lambda: self._check_all(False)).pack(side="left", padx=4)
        ttk.Label(row, text="Preset").pack(side="left", padx=(12, 4))
        self.preset = tk.StringVar(value="full")
        cb = ttk.Combobox(row, textvariable=self.preset, values=("full", "quick"), state="readonly", width=7)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.apply_preset(self.preset.get()))

        right = ttk.Frame(pw)
        pw.add(right, weight=3)
        self.settings = ttk.LabelFrame(right, text="Settings", padding=P)
        self.settings.pack(fill="x")
        resf = ttk.LabelFrame(right, text="Results", padding=(P, 6))
        resf.pack(fill="both", expand=True, pady=(P, 0))
        self.res = ttk.Treeview(resf, columns=("status", "time", "summary"), show="tree headings", height=7)
        for c, w, txt in (("#0", 200, "Test"), ("status", 80, "Status"), ("time", 64, "Time (s)"), ("summary", 420, "Summary")):
            self.res.heading(c, text=txt)
            self.res.column(c, width=w, stretch=(c == "summary"))
        for s, col in self.COLORS.items():
            self.res.tag_configure(s, foreground=col)
        self.res.pack(fill="x")
        self.res.bind("<<TreeviewSelect>>", lambda _e: self._show_details())
        logf = ttk.Frame(resf)
        logf.pack(fill="both", expand=True, pady=(6, 0))
        self.log = tk.Text(logf, height=9, wrap="none", font=("Consolas", 9), relief="solid", borderwidth=1, state="disabled")
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        bar = ttk.Frame(self, padding=P)
        bar.pack(fill="x", side="bottom")
        pw.pack(fill="both", expand=True, padx=P, pady=(P, 0))
        self.prog = ttk.Progressbar(bar, mode="determinate", length=200, maximum=1.0)
        self.prog.pack(side="left")
        self.stat = tk.StringVar(value="Ready.")
        ttk.Label(bar, textvariable=self.stat, style="Sub.TLabel").pack(side="left", padx=10)
        ttk.Button(bar, text="Close", command=self._close).pack(side="right")
        ttk.Button(bar, text="Export report…", command=self._export).pack(side="right", padx=4)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side="right", padx=4)
        self.run_btns = [
            ttk.Button(bar, text="Run all", command=lambda: self.run_ids(list(app_tests.REGISTRY))),
            ttk.Button(bar, text="Run selected", style="Accent.TButton",
                       command=lambda: self.run_ids([t for t, c in self.checked.items() if c])),
            ttk.Button(bar, text="Run this test", command=lambda: self.current and self.run_ids([self.current])),
        ]
        for b in self.run_btns:
            b.pack(side="right", padx=4)

    # ------------------------------------------------------------ test list
    def _tree_click(self, ev):
        if self.tree.identify_column(ev.x) != "#1":
            return
        iid = self.tree.identify_row(ev.y)
        if not iid:
            return
        if iid in app_tests.REGISTRY:
            self.checked[iid] = not self.checked[iid]
        else:                                                   # category row: toggle all its tests
            kids = self.tree.get_children(iid)
            new = not all(self.checked[k] for k in kids)
            for k in kids:
                self.checked[k] = new
        self._refresh_checks()
        return "break"

    def _check_all(self, v: bool):
        for k in self.checked:
            self.checked[k] = v
        self._refresh_checks()

    def _refresh_checks(self):
        for cat in self.tree.get_children(""):
            kids = self.tree.get_children(cat)
            for k in kids:
                self.tree.set(k, "run", self.CHECK if self.checked[k] else self.UNCHECK)
            self.tree.set(cat, "run", self.CHECK if all(self.checked[k] for k in kids) else self.UNCHECK)
        n = sum(self.checked.values())
        self.run_btns[1].configure(text=f"Run selected ({n})")

    def _tree_select(self, _e=None):
        sel = self.tree.selection()
        if sel and sel[0] in app_tests.REGISTRY and sel[0] != self.current:
            self.focus_test(sel[0])

    def focus_test(self, tid: str):
        self.current = tid
        if self.tree.selection() != (tid,):
            self.tree.selection_set(tid)
            self.tree.see(tid)
        self._build_form(app_tests.REGISTRY[tid])
        self._refresh_checks()

    def apply_preset(self, preset: str):
        quick = preset == "quick"
        self.preset.set(preset)
        self.values = {tid: tc.defaults(quick) for tid, tc in app_tests.REGISTRY.items()}
        if self.current:
            self._build_form(app_tests.REGISTRY[self.current])
        self.stat.set(f"{preset.capitalize()} settings applied to every test.")

    # ------------------------------------------------------------ settings form
    def _build_form(self, tc):
        for w in self.settings.winfo_children():
            w.destroy()
        self.settings.configure(text=f"Settings — {tc.name}")
        ttk.Label(self.settings, text=tc.description, wraplength=int(640 * dpi_scale(self)), justify="left",
                  style="Sub.TLabel").grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        vals = self.values[tc.id]
        self._form_vars = {}
        if not tc.params:
            ttk.Label(self.settings, text="This test has no settings.").grid(row=1, column=0, sticky="w")
        r = 1
        for p in tc.params:
            ttk.Label(self.settings, text=p.label).grid(row=r, column=0, sticky="nw", padx=(0, 10), pady=3)
            cur = vals.get(p.name, p.default)
            if p.kind == "choice":
                var = tk.StringVar(value=str(cur))
                ttk.Combobox(self.settings, textvariable=var, values=[str(c) for c in p.choices], state="readonly",
                             width=14).grid(row=r, column=1, sticky="w", pady=3)
            elif p.kind in ("int", "float"):
                var = tk.StringVar(value=f"{cur:g}" if p.kind == "float" else str(cur))
                if p.kind == "int":
                    inc, fmt = 1, {}
                else:                                   # a round step: 10^floor(log10(range/10))
                    span = (p.hi - p.lo) if p.lo is not None and p.hi is not None else 1.0
                    inc, fmt = 10 ** math.floor(math.log10(span / 10)), {"format": "%.4g"}
                ttk.Spinbox(self.settings, textvariable=var, from_=p.lo if p.lo is not None else -1e9,
                            to=p.hi if p.hi is not None else 1e9, increment=inc, width=12, **fmt).grid(
                    row=r, column=1, sticky="w", pady=3)
            elif p.kind == "bool":
                var = tk.BooleanVar(value=bool(cur))
                ttk.Checkbutton(self.settings, variable=var).grid(row=r, column=1, sticky="w", pady=3)
            elif p.kind == "multi":
                box = ttk.Frame(self.settings)
                box.grid(row=r, column=1, columnspan=3, sticky="w", pady=3)
                var = {}
                for i, c in enumerate(p.choices):
                    v = tk.BooleanVar(value=c in cur)
                    v.trace_add("write", lambda *_a, n=p.name, d=var: self._store_multi(n, d))
                    var[c] = v
                    ttk.Checkbutton(box, text=c, variable=v).grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 14))
                self._form_vars[p.name] = var
                r += 1
                continue
            else:
                var = tk.StringVar(value=str(cur))
                ttk.Entry(self.settings, textvariable=var, width=30).grid(row=r, column=1, columnspan=2, sticky="w", pady=3)
            var.trace_add("write", lambda *_a, n=p.name, v=var: self._store(n, v))
            self._form_vars[p.name] = var
            if p.help or p.lo is not None:
                rng = f"{p.lo:g} – {p.hi:g}" if p.lo is not None and p.hi is not None else ""
                ttk.Label(self.settings, text="  ".join(x for x in (p.help, rng) if x), style="Sub.TLabel").grid(
                    row=r, column=2, sticky="w", padx=(10, 0))
            r += 1
        ttk.Button(self.settings, text="Reset to defaults", command=self._reset_current).grid(
            row=r, column=0, sticky="w", pady=(8, 0))

    def _store(self, name, var):
        try:
            self.values[self.current][name] = var.get()
        except tk.TclError:
            pass

    def _store_multi(self, name, d):
        self.values[self.current][name] = [c for c, v in d.items() if v.get()]

    def _reset_current(self):
        tc = app_tests.REGISTRY[self.current]
        self.values[tc.id] = tc.defaults(self.preset.get() == "quick")
        self._build_form(tc)

    # ------------------------------------------------------------ running
    def run_ids(self, ids: list[str]):
        if self._running:
            return messagebox.showinfo(APP_NAME, "Tests are already running — press Stop first.", parent=self)
        if not ids:
            return messagebox.showinfo(APP_NAME, "No tests selected. Click ☐ next to a test to include it.", parent=self)
        self._running = True
        self._cancel.clear()
        jobs = [(tid, dict(self.values[tid])) for tid in ids]
        for tid, _ in jobs:
            self._set_row(tid, "QUEUED", "", "")
        self._log_clear()
        self.prog.configure(value=0)
        self.stop_btn.configure(state="normal")
        for b in self.run_btns:
            b.configure(state="disabled")
        self.stat.set(f"Running {len(jobs)} test(s)…")
        threading.Thread(target=self._worker, args=(jobs,), daemon=True).start()

    def _worker(self, jobs):
        n = len(jobs)
        for k, (tid, vals) in enumerate(jobs):
            if self._cancel.is_set():
                res = app_tests.Result(tid, app_tests.REGISTRY[tid].name, "CANCELLED", 0.0, "Not run (stopped)")
                self._q.put(("result", res))
                continue
            self._q.put(("start", tid, k, n))
            ctx = app_tests.Ctx(log=lambda m: self._q.put(("log", m)),
                                progress=lambda i, m, k=k: self._q.put(("prog", (k + (i / m if m else 0)) / n)),
                                cancel=self._cancel)
            res = app_tests.run_test(tid, vals, ctx)
            self._q.put(("result", res))
        self._q.put(("done",))

    def _poll(self):
        try:
            while True:
                ev = self._q.get_nowait()
                kind = ev[0]
                if kind == "start":
                    _, tid, k, n = ev
                    self._set_row(tid, "RUNNING", "", "")
                    self._log(f"▶ {app_tests.REGISTRY[tid].name}  [{k + 1}/{n}]")
                    self.stat.set(f"Running {app_tests.REGISTRY[tid].name} ({k + 1}/{n})…")
                elif kind == "log":
                    self._log(ev[1])
                elif kind == "prog":
                    self.prog.configure(value=ev[1])
                elif kind == "result":
                    r = ev[1]
                    self.results[r.test_id] = r
                    self._set_row(r.test_id, r.status, f"{r.seconds:.1f}", r.summary)
                    if r.status != "CANCELLED" or r.seconds:
                        self._log(f"  → {r.status}: {r.summary}\n")
                elif kind == "done":
                    self._running = False
                    self.prog.configure(value=1.0)
                    self.stop_btn.configure(state="disabled")
                    for b in self.run_btns:
                        b.configure(state="normal")
                    st = [r.status for r in self.results.values()]
                    self.stat.set("Done — " + ", ".join(f"{s} {st.count(s)}" for s in ("PASS", "FAIL", "ERROR", "SKIP", "CANCELLED")
                                                         if st.count(s)))
        except queue.Empty:
            pass
        self._after = self.after(100, self._poll)

    def _stop(self):
        self._cancel.set()
        self.stat.set("Stopping after the current step…")

    def _set_row(self, tid, status, secs, summary):
        name = app_tests.REGISTRY[tid].name
        if self.res.exists(tid):
            self.res.item(tid, values=(status, secs, summary), tags=(status,))
        else:
            self.res.insert("", "end", iid=tid, text=name, values=(status, secs, summary), tags=(status,))

    def _show_details(self):
        sel = self.res.selection()
        if sel and sel[0] in self.results:
            r = self.results[sel[0]]
            import json
            self._log(f"— details: {r.name}\n" + json.dumps(r.details, indent=1, ensure_ascii=False, default=str)[:4000])

    def _log(self, msg: str):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _log_clear(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _export(self):
        if not self.results:
            return messagebox.showinfo(APP_NAME, "Run some tests first.", parent=self)
        p = filedialog.asksaveasfilename(parent=self, title="Export test report", initialfile="orm_stego_test_report.txt",
                                         defaultextension=".txt", filetypes=[("Text report", "*.txt"), ("JSON", "*.json")])
        if not p:
            return
        res = [self.results[t] for t in app_tests.REGISTRY if t in self.results]
        data = app_tests.report_json(res, APP_VERSION) if p.lower().endswith(".json") else app_tests.report_text(res, APP_VERSION)
        try:
            atomic_write(p, data.encode("utf-8"))
        except OSError as exc:
            return messagebox.showerror(APP_NAME, f"Could not save:\n{exc}", parent=self)
        self.stat.set(f"Report saved to {p}")

    def _close(self):
        if self._running and not messagebox.askyesno(APP_NAME, "Tests are running. Stop them and close?", parent=self):
            return
        self._cancel.set()
        try:
            self.after_cancel(self._after)
        except (tk.TclError, AttributeError):
            pass
        self.destroy()


def selftest() -> int:
    """Headless check used by build_app.py on the packaged exe: exit code 0 = hide/reveal round-trip works."""
    try:
        msg = "self-test ✓".encode()
        key = new_key()
        pngs = hide(msg, "", key)
        ok = reveal(pngs, key)[1] == msg
        try:
            reveal(pngs, key + "x")
            ok = False
        except InvalidTag:
            pass
        return 0 if ok else 1
    except Exception:  # noqa: BLE001
        return 2


def run_suite_headless(report_path: str) -> int:
    """`ORMStego.exe --run-tests report.txt`: every test in quick mode, report written to a file (no console needed)."""
    res = [app_tests.run_test(tid, quick=True, ctx=app_tests.Ctx(log=lambda m: None)) for tid in app_tests.REGISTRY]
    atomic_write(report_path, app_tests.report_text(res, APP_VERSION).encode("utf-8"))
    return 0 if all(r.status in ("PASS", "SKIP") for r in res) else 1


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    if "--run-tests" in sys.argv:
        i = sys.argv.index("--run-tests")
        sys.exit(run_suite_headless(sys.argv[i + 1] if len(sys.argv) > i + 1 else "orm_stego_test_report.txt"))
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001 — older Windows
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
