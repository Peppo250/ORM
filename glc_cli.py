#!/usr/bin/env python3
"""Send PNG(s) + a key.  Cover size is chosen from the payload; big payloads use several covers.
  python3 glc_cli.py hide   -k KEY (-m "text" | -f file) -o texture.png [--basis value|gradient]
  python3 glc_cli.py reveal -k KEY -i texture.png [more.png ...] [-o outfile]
Works for text, images, audio, any file (the file name is stored and restored).
"""
import argparse, sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cryptography.exceptions import InvalidTag
from orm_hbre import glc

ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
h = sub.add_parser("hide"); h.add_argument("-k", "--key", required=True)
h.add_argument("-m", "--message"); h.add_argument("-f", "--file"); h.add_argument("-o", "--out", default="texture_orm.png")
h.add_argument("--basis", default=glc.DEFAULT_BASIS, choices=["gradient", "value"])
h.add_argument("--robust", action="store_true", help="robust tier: survives BC7/JPEG/noise/resize; ~155 B @256px, ~730 B @512px (gradient basis)")
r = sub.add_parser("reveal"); r.add_argument("-k", "--key", required=True)
r.add_argument("-i", "--image", required=True, nargs="+"); r.add_argument("-o", "--out")
r.add_argument("--basis", default=glc.DEFAULT_BASIS, choices=["gradient", "value"])
a = ap.parse_args()
if a.cmd == "hide":
    data = open(a.file, "rb").read() if a.file else (a.message or "").encode()
    name = os.path.basename(a.file) if a.file else ""
    if not data: sys.exit("Nothing to hide (use -m or -f).")
    if a.robust:
        pngs = [glc.encode_png(data, a.key, name=name, basis="gradient", tier="robust")]
    else:
      pl = glc.plan(len(glc.pack_container(data, name)), a.basis)
      pngs = [glc.encode_png(data, a.key, name=name, basis=a.basis)] if pl["covers"] == 1 else glc.encode_multi(data, a.key, name=name, basis=a.basis)
    base, ext = os.path.splitext(a.out)
    for i, p in enumerate(pngs):
        path = a.out if len(pngs) == 1 else f"{base}_{i+1:03d}{ext}"; open(path, "wb").write(p)
        print(f"Wrote {path} ({len(p)//1024} kB)")
    print(f"Hid {len(data)} bytes in {len(pngs)} cover(s).")
else:
    try:
        pngs = [open(p, "rb").read() for p in a.image]
        name, out = glc.decode_payload(pngs[0], a.key, a.basis) if len(pngs) == 1 else glc.decode_multi(pngs, a.key, a.basis)
    except InvalidTag: sys.exit("Wrong key, or the image was changed after it was created.")
    if name:   # the stored name comes from the sender: keep only a plain file name (no directories / devices)
        name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name.replace("\\", "/").split("/")[-1]).strip(" .")
        if not name or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
            name = "revealed.bin"
    dest = a.out or (name or None)
    if dest: open(dest, "wb").write(out); print(f"Recovered {len(out)} bytes -> {dest}")
    else:
        try: print(out.decode())
        except UnicodeDecodeError: sys.exit("Binary payload; use -o to save it.")
