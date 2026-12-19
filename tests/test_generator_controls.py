"""Generator controls: metallic layer styling, generator presets, and the Hide-tab generate / variation / save flow.

    python -m unittest tests.test_generator_controls -v
"""
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                   # noqa: E402
from PIL import Image                                # noqa: E402
from cryptography.exceptions import InvalidTag       # noqa: E402

from orm_hbre import glc                             # noqa: E402
from orm_hbre.procedural import generate_orm         # noqa: E402
from orm_hbre.metallic import MetallicStyle, metallic_layer, restyle_png, to_u8   # noqa: E402

KEY = "generator-controls-test-key-1234"
TEST_PRESET = "gradient-smooth"


def ensure_test_preset():
    """A known-good loading for gradient-smooth at 128 px (exp38: raw BER <= 0.3 %, 0/40 first-attempt failures)."""
    if (TEST_PRESET, 128) not in glc._K_TABLE:
        glc.register_preset_k(TEST_PRESET, 128, (4, 3, 3), (6,))


class Metallic(unittest.TestCase):
    def test_default_matches_library(self):
        for s, seed in ((128, 0), (128, 99), (256, 7)):
            self.assertTrue(np.array_equal(generate_orm((s, s), seed=seed).as_rgb_uint8()[:, :, 2],
                                           to_u8(metallic_layer(s, MetallicStyle(), seed))))

    def test_restyle_keeps_message_and_rg(self):
        png = glc.encode_png(b"metallic", KEY)
        before = np.array(Image.open(io.BytesIO(png)))
        for st in (MetallicStyle(coverage=0.0), MetallicStyle(coverage=1.0, strength=0.3),
                   MetallicStyle(octaves=8, scale=32, persistence=0.95, micro_noise=0.2, seed=12345)):
            p2 = restyle_png(png, st)
            after = np.array(Image.open(io.BytesIO(p2)))
            self.assertTrue(np.array_equal(before[:, :, :2], after[:, :, :2]))      # R and G untouched
            self.assertEqual(glc.decode_any(p2, KEY)[1], b"metallic")

    def test_fixed_seed_is_deterministic_random_seed_is_not(self):
        png = glc.encode_png(b"x", KEY)
        a = restyle_png(png, MetallicStyle(seed=5))
        b = restyle_png(png, MetallicStyle(seed=5))
        self.assertEqual(a, b)
        c = restyle_png(png, MetallicStyle())
        d = restyle_png(png, MetallicStyle())
        self.assertNotEqual(np.array(Image.open(io.BytesIO(c)))[:, :, 2].tobytes(),
                            np.array(Image.open(io.BytesIO(d)))[:, :, 2].tobytes())

    def test_validation(self):
        for bad in (dict(coverage=1.5), dict(octaves=0), dict(scale=1), dict(strength=-0.1), dict(seed=-1),
                    dict(edge_softness=0.0)):
            with self.assertRaises(ValueError):
                MetallicStyle(**bad).validate()


class Presets(unittest.TestCase):
    def setUp(self):
        ensure_test_preset()

    def test_split_join(self):
        self.assertEqual(glc.split_basis("gradient"), ("gradient", "standard"))
        self.assertEqual(glc.split_basis("value-detailed"), ("value", "detailed"))
        self.assertEqual(glc.join_basis("gradient", "standard"), "gradient")
        with self.assertRaises(ValueError):
            glc.split_basis("gradient-nonsense")

    def test_standard_unchanged(self):
        self.assertEqual(glc.capacity(128, "gradient")["max_container_bytes"], 1827)
        self.assertEqual(glc._basis_code("gradient"), 2)
        self.assertEqual(glc._basis_code("value"), 1)
        self.assertEqual(glc.make_profile(256, "gradient")["rough"]["octs"], (glc._n_rough(256), 5, 0.55))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_samples_decode.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_preset_roundtrip_autodetected(self):
        data = os.urandom(800)
        png = glc.encode_png(data, KEY, basis=TEST_PRESET, size=128)
        name, out, basis = glc.decode_any(png, KEY)
        self.assertEqual((out, basis), (data, TEST_PRESET))

    def test_preset_is_bound_to_its_generator(self):
        png = glc.encode_png(b"bound", KEY, basis=TEST_PRESET, size=128)
        with self.assertRaises(InvalidTag):
            glc.decode_payload(png, KEY, "gradient", geometry=False)      # standard generator must not authenticate it
        self.assertNotEqual(glc._basis_code(TEST_PRESET), glc._basis_code("gradient"))

    def test_preset_changes_the_texture(self):
        p = glc.make_profile(128, TEST_PRESET)
        self.assertEqual(p["rough"]["octs"][2], glc.PRESETS["smooth"]["rough"])

    def test_uncalibrated_preset_rejected(self):
        with self.assertRaises(ValueError):
            glc.make_profile(1024, "gradient-detailed")

    def test_robust_and_minmax_only_standard(self):
        with self.assertRaises(ValueError):
            glc.capacity(256, TEST_PRESET, "robust")


class HideFlow(unittest.TestCase):
    def test_generate_variation_save(self):
        import desktop_app as A
        ensure_test_preset()
        try:
            app = A.App()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"no display: {exc}")
        try:
            app._example()
            app.hide_key.set(A.new_key())
            app.metal_mode.set("custom")
            app.metal_style = MetallicStyle(coverage=0.8, octaves=4, seed=3)
            app._metal_changed()

            def wait():
                t = time.time()
                while app._busy and time.time() - t < 120:
                    app.update(); time.sleep(0.05)
                app.update()
            app._do_hide(); wait()
            first = app._generated["pngs"][0]
            self.assertTrue(app._generated["custom_metal"])
            self.assertEqual(str(app.save_tex_btn.cget("state")), "normal")
            app._do_hide(); wait()                                       # New variation
            self.assertNotEqual(first, app._generated["pngs"][0])
            for v in A.VIEWS:                                            # every preview view renders
                app.view.set(v); app._show_preview()
            with tempfile.TemporaryDirectory() as d:
                target = os.path.join(d, "out.png")
                orig = A.filedialog.asksaveasfilename
                A.filedialog.asksaveasfilename = lambda **kw: target
                try:
                    app._save_textures()
                finally:
                    A.filedialog.asksaveasfilename = orig
                with open(target, "rb") as fh:
                    saved = fh.read()
                self.assertEqual(saved, app._generated["pngs"][0])
                self.assertEqual(A.reveal([saved], app.hide_key.get())[1], app.msg.get("1.0", "end-1c").encode())
            # preset selection reaches the encoder
            app.metal_mode.set("key"); app._metal_changed()
            app.basis.set("gradient"); app._noise_changed()
            app.preset.set(A.preset_label("smooth")); app._update_plan()
            self.assertEqual(app._current_basis(), TEST_PRESET)
            app._do_hide(); wait()
            self.assertEqual(app._generated["basis"], TEST_PRESET)
            app.robust.set(True); app._robust_changed()
            self.assertEqual(app._current_basis(), "gradient")
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
