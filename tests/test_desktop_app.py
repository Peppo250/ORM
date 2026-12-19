"""Tests for the desktop app's core logic and the GLC decode helpers it uses.

    python -m unittest tests.test_desktop_app -v
"""
import io
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PIL import Image                                # noqa: E402
from cryptography.exceptions import InvalidTag       # noqa: E402

import desktop_app as A                              # noqa: E402
from orm_hbre import glc                             # noqa: E402

KEY = "test-key-Zq8#long-enough"


class RoundTrip(unittest.TestCase):
    def test_text_gradient(self):
        pngs = A.hide("héllo wörld ✓".encode(), "", KEY)
        self.assertEqual(len(pngs), 1)
        name, data, basis = A.reveal(pngs, KEY)
        self.assertEqual((name, data.decode(), basis), ("", "héllo wörld ✓", "gradient"))
        self.assertEqual(A.as_text(name, data), "héllo wörld ✓")

    def test_value_basis_detected(self):
        pngs = A.hide(b"value-noise message", "", KEY, basis="value")
        self.assertEqual(A.reveal(pngs, KEY)[1:], (b"value-noise message", "value"))

    def test_robust_tier(self):
        pngs = A.hide(b"robust message", "", KEY, robust=True)
        self.assertEqual(Image.open(io.BytesIO(pngs[0])).size, (256, 256))
        self.assertEqual(A.reveal(pngs, KEY)[1], b"robust message")

    def test_file_name_restored_binary(self):
        blob = os.urandom(700)
        name, data, _ = A.reveal(A.hide(blob, "photo.jpg", KEY), KEY)
        self.assertEqual((name, data), ("photo.jpg", blob))
        self.assertIsNone(A.as_text(name, data))

    def test_cover_size_scales_with_payload(self):
        sizes = []
        for n in (100, 3000, 9000):
            pngs = A.hide(os.urandom(n), "x.bin", KEY)
            sizes.append(Image.open(io.BytesIO(pngs[0])).size[0])
        self.assertEqual(sizes, [128, 256, 512])

    def test_multi_cover(self):
        blob = os.urandom(3000)
        pngs = glc.encode_multi(blob, KEY, name="big.bin", max_size=128)   # force a split cheaply
        self.assertGreater(len(pngs), 1)
        self.assertEqual(A.reveal(pngs, KEY)[:2], ("big.bin", blob))
        self.assertEqual(A.reveal(list(reversed(pngs)), KEY)[1], blob)      # order does not matter


class Rejections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.png = A.hide(b"secret", "", KEY)

    def test_wrong_key(self):
        with self.assertRaises(InvalidTag):
            A.reveal(self.png, KEY + "x")

    def test_tampered_image(self):
        im = Image.open(io.BytesIO(self.png[0]))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=90)       # lossy re-save destroys a standard-tier payload
        b2 = io.BytesIO()
        Image.open(b).convert("RGB").save(b2, "PNG")
        with self.assertRaises(InvalidTag):
            A.reveal([b2.getvalue()], KEY)

    def test_missing_part_reports_clearly(self):
        pngs = glc.encode_multi(os.urandom(3000), KEY, name="big.bin", max_size=128)
        with self.assertRaisesRegex(ValueError, "Missing parts"):
            A.reveal(pngs[:-1] if len(pngs) > 2 else pngs[:1] + pngs[:1], KEY)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            A.hide(b"", "", KEY)
        with self.assertRaises(ValueError):
            A.hide(b"x", "", "")
        with self.assertRaises(ValueError):
            A.reveal([], KEY)


class Compatibility(unittest.TestCase):
    def test_decode_any_matches_decode_payload(self):
        for basis in ("gradient", "value"):
            png = glc.encode_png(b"compat " + basis.encode(), KEY, name="n.txt", basis=basis)
            self.assertEqual(glc.decode_payload(png, KEY, basis), glc.decode_any(png, KEY)[:2])

    def test_decode_multi_default_unchanged(self):
        blob = os.urandom(2500)
        pngs = glc.encode_multi(blob, KEY, max_size=128)
        self.assertEqual(glc.decode_multi(pngs, KEY)[1], blob)


class Security(unittest.TestCase):
    def test_safe_filename(self):
        cases = {
            "../../Startup/evil.bat": "evil.bat",
            "..\\..\\x.exe": "x.exe",
            "C:\\Windows\\win.ini": "win.ini",
            "CON": "revealed.bin",
            "nul.txt": "revealed.bin",
            "a<b>:c?.txt": "a_b__c_.txt",
            "...": "revealed.bin",
            "normal name.pdf": "normal name.pdf",
        }
        for raw, want in cases.items():
            self.assertEqual(A.safe_filename(raw), want, raw)

    def test_reveal_strips_hostile_stored_name(self):
        png = glc.encode_png(b"payload", KEY, name="../../evil.bat")   # a hostile sender
        self.assertEqual(A.reveal([png], KEY)[0], "evil.bat")

    def test_cli_does_not_escape_cwd(self):
        png = glc.encode_png(b"payload", KEY, name="../escaped.txt")
        with tempfile.TemporaryDirectory() as d:
            work = os.path.join(d, "work")
            os.mkdir(work)
            p = os.path.join(work, "t.png")
            with open(p, "wb") as fh:
                fh.write(png)
            r = subprocess.run([sys.executable, os.path.join(ROOT, "glc_cli.py"), "reveal", "-k", KEY, "-i", p],
                               cwd=work, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "escaped.txt")))
            self.assertTrue(os.path.exists(os.path.join(work, "escaped.txt")))

    def test_key_strength(self):
        self.assertLess(A.key_bits("password"), A.MIN_KEY_BITS)
        self.assertLess(A.key_bits("aaaaaaaaaaaaaaaaaaaa"), A.MIN_KEY_BITS)
        k = A.new_key()
        self.assertEqual(len(k), 24)
        self.assertGreaterEqual(A.key_bits(k), 80)
        self.assertNotEqual(k, A.new_key())

    def test_oversized_image_rejected_before_decode(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "huge.png")
            Image.new("RGB", (A.MAX_PNG_SIDE + 1, 8)).save(p)
            with self.assertRaisesRegex(ValueError, "larger than any texture"):
                A.check_texture_file(p)
            q = os.path.join(d, "junk.png")
            with open(q, "wb") as fh:
                fh.write(b"not an image")
            with self.assertRaisesRegex(ValueError, "not a readable image"):
                A.check_texture_file(q)

    def test_payload_limits(self):
        cap = glc.capacity(512, "gradient")["max_container_bytes"]
        p = A.plan_for(b"", "", "gradient", False, container=(A.MAX_COVERS + 1) * cap)
        self.assertFalse(p["ok"])
        p = A.plan_for(b"", "", "gradient", True, container=10_000)
        self.assertFalse(p["ok"])

    def test_atomic_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out.png")
            A.atomic_write(p, b"abc")
            A.atomic_write(p, b"defg")
            with open(p, "rb") as fh:
                self.assertEqual(fh.read(), b"defg")
            self.assertEqual(os.listdir(d), ["out.png"])      # no temp files left behind


class Helpers(unittest.TestCase):
    def test_output_paths(self):
        self.assertEqual(A.output_paths("a/t.png", 1), ["a/t.png"])
        self.assertEqual(A.output_paths("t.png", 3), ["t_001.png", "t_002.png", "t_003.png"])

    def test_gui_builds(self):
        try:
            app = A.App()
        except Exception as exc:  # noqa: BLE001 — no display (CI)
            self.skipTest(f"no display: {exc}")
        app.update_idletasks()
        app._example()
        self.assertIn("px", app.plan_var.get())
        app.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
