"""Build the Windows desktop app (no Python needed on the target machine).

    python tools/build_app.py

Produces in release/:
    ORMStego-<version>-windows-x64.zip   folder build: unzip, double-click ORMStego.exe (fastest start)
    ORMStego-<version>-windows-x64.exe   single-file build (unpacks itself to a temp folder on each start)
    SHA256SUMS.txt
Each build is checked with `ORMStego.exe --selftest` (headless hide -> reveal -> wrong-key round trip).
"""
from __future__ import annotations
import hashlib, os, re, shutil, subprocess, sys, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BUILD, DIST, REL = (os.path.join(ROOT, d) for d in ("build", "dist", "release"))
ASSETS = os.path.join(ROOT, "assets")
NAME = "ORMStego"
EXCLUDES = ["torch", "torchvision", "matplotlib", "sklearn", "skimage", "pywt", "IPython", "pandas", "pytest",
            "notebook", "jupyter", "sympy", "numba", "cv2", "flask"]


def version() -> str:
    m = re.search(r'APP_VERSION = "([^"]+)"', open(os.path.join(ROOT, "desktop_app.py"), encoding="utf-8").read())
    return m.group(1)


def make_icon():
    """App icon = a tile of the project's own procedural ORM texture."""
    from PIL import Image, ImageDraw
    from orm_hbre.procedural import generate_orm
    os.makedirs(ASSETS, exist_ok=True)
    rgb = generate_orm((256, 256), seed=7).as_rgb_uint8()
    img = Image.fromarray(rgb).convert("RGBA")
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, 255, 255], radius=48, fill=255)
    img.putalpha(mask)
    img.save(os.path.join(ASSETS, "app.png"))
    img.save(os.path.join(ASSETS, "app.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def pyinstaller(onefile: bool):
    args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--name", NAME,
            "--icon", os.path.join(ASSETS, "app.ico"),
            "--add-data", f"{os.path.join(ASSETS, 'app.png')}{os.pathsep}assets",
            "--add-data", f"{os.path.join(ROOT, 'orm_hbre', 'presets_k.json')}{os.pathsep}orm_hbre",
            "--distpath", os.path.join(DIST, "onefile" if onefile else "onedir"),
            "--workpath", os.path.join(BUILD, "onefile" if onefile else "onedir"),
            "--specpath", BUILD, "--paths", ROOT]
    args += ["--onefile"] if onefile else ["--onedir"]
    for m in EXCLUDES:
        args += ["--exclude-module", m]
    args.append(os.path.join(ROOT, "desktop_app.py"))
    subprocess.run(args, check=True, cwd=ROOT)


def selftest(exe: str):
    r = subprocess.run([exe, "--selftest"], timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"self-test failed for {exe} (exit {r.returncode})")
    print("self-test OK:", exe)
    report = os.path.join(BUILD, os.path.basename(os.path.dirname(exe)) + "_suite.txt")
    r = subprocess.run([exe, "--run-tests", report], timeout=1800)     # the Tests-menu suite, inside the frozen app
    print(open(report, encoding="utf-8").read() if os.path.exists(report) else "(no report)")
    if r.returncode != 0:
        raise SystemExit(f"bundled test suite failed for {exe} (exit {r.returncode})")
    print("bundled test suite OK:", exe)


README_FIRST = """ORM Texture Stego {v} — Windows desktop app
===========================================

Start: double-click ORMStego.exe. No Python or other installation needed.

Windows SmartScreen may say "Windows protected your PC" because the app is not code-signed
(an undergraduate research project). Click "More info" -> "Run anyway". The SHA-256 of every
release file is in SHA256SUMS.txt on the release page if you want to verify the download.

Try it: Edit -> Load example message, then Generate texture. Help -> How it works.
Sample textures to reveal (with their keys) are in data/samples/app_textures/ in the repository.

Source, paper data and documentation: https://github.com/Peppo250/ORM
Research prototype — not audited security software. Keep textures as lossless PNG.
"""


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    if not os.path.exists(os.path.join(ROOT, "orm_hbre", "presets_k.json")):
        raise SystemExit("orm_hbre/presets_k.json missing: run experiments/exp38_generator_presets.py first")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")   # reports contain non-ASCII; Windows console is cp1252
        except (AttributeError, ValueError):
            pass
    v = version()
    for d in (BUILD, DIST):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(REL, exist_ok=True)
    make_icon()

    pyinstaller(onefile=False)
    folder = os.path.join(DIST, "onedir", NAME)
    selftest(os.path.join(folder, NAME + ".exe"))
    with open(os.path.join(folder, "README_FIRST.txt"), "w", encoding="utf-8") as fh:
        fh.write(README_FIRST.format(v=v))
    zpath = os.path.join(REL, f"{NAME}-{v}-windows-x64.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for base, _, files in os.walk(folder):
            for f in files:
                full = os.path.join(base, f)
                z.write(full, os.path.join(NAME, os.path.relpath(full, folder)))

    pyinstaller(onefile=True)
    one = os.path.join(DIST, "onefile", NAME + ".exe")
    selftest(one)
    epath = os.path.join(REL, f"{NAME}-{v}-windows-x64.exe")
    shutil.copy2(one, epath)

    with open(os.path.join(REL, "SHA256SUMS.txt"), "w", newline="\n") as fh:   # LF: sha256sum -c works everywhere
        for p in (zpath, epath):
            fh.write(f"{sha256(p)}  {os.path.basename(p)}\n")
    for p in (zpath, epath):
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
