"""Tests for the in-app test suite (Tests menu) and its window.

    python -m unittest tests.test_app_tests -v
"""
import json
import os
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app_tests as T      # noqa: E402


class SuiteLogic(unittest.TestCase):
    def test_registry(self):
        self.assertGreaterEqual(len(T.REGISTRY), 9)
        for tc in T.REGISTRY.values():
            self.assertTrue(tc.name and tc.category and tc.description)
            tc.validate(tc.defaults())             # defaults are always valid
            tc.validate(tc.defaults(quick=True))

    def test_every_test_passes_quick(self):
        for tid in T.REGISTRY:
            with self.subTest(test=tid):
                logs = []
                r = T.run_test(tid, quick=True, ctx=T.Ctx(log=logs.append))
                self.assertEqual(r.status, "PASS", f"{tid}: {r.summary}\n" + "\n".join(logs))
                self.assertGreater(r.seconds, 0)

    def test_custom_settings_are_used(self):
        r = T.run_test("roundtrip", {"basis": "value", "size": "256", "trials": 2, "load": 0.5})
        self.assertEqual(r.status, "PASS", r.summary)
        self.assertEqual((r.params["basis"], r.params["size"], r.details["trials"]), ("value", 256, 2))

    def test_invalid_settings_reported(self):
        self.assertEqual(T.run_test("roundtrip", {"trials": 0}).status, "ERROR")
        self.assertEqual(T.run_test("roundtrip", {"size": "999"}).status, "ERROR")
        self.assertEqual(T.run_test("robustness", {"attacks": []}).status, "ERROR")
        self.assertEqual(T.run_test("scaling", {"sizes": "12, abc"}).status, "ERROR")

    def test_impossible_combination_skipped(self):
        r = T.run_test("roundtrip", {"basis": "value", "tier": "robust", "size": 256})
        self.assertEqual(r.status, "SKIP")

    def test_cancel(self):
        ev = threading.Event()
        ev.set()
        r = T.run_test("roundtrip", {"trials": 5}, ctx=T.Ctx(log=lambda m: None, cancel=ev))
        self.assertEqual(r.status, "CANCELLED")

    def test_standard_tier_attacks_never_wrong(self):
        r = T.run_test("robustness", {"tier": "std", "size": 256, "trials": 1,
                                       "attacks": ["BC7 (simulated)", "JPEG", "Gaussian noise"]})
        self.assertEqual(r.status, "PASS", r.summary)            # all REJECT, none WRONG
        self.assertEqual(sum(c["WRONG"] for c in r.details["by_attack"].values()), 0)

    def test_reports(self):
        res = [T.run_test("capacity"), T.run_test("kdf", quick=True)]
        txt = T.report_text(res, "9.9")
        self.assertIn("Capacity table", txt)
        self.assertIn("PASS 2", txt)
        js = json.loads(T.report_json(res, "9.9"))
        self.assertEqual([r["test_id"] for r in js["results"]], ["capacity", "kdf"])


class SuiteWindow(unittest.TestCase):
    def test_window(self):
        import desktop_app as A
        try:
            app = A.App()
        except Exception as exc:  # noqa: BLE001 — no display
            self.skipTest(f"no display: {exc}")
        try:
            app._open_tests()
            win = app._tests_win
            for tid in T.REGISTRY:                       # every settings form builds
                win.focus_test(tid)
                app.update()
                self.assertEqual(set(win._form_vars), {p.name for p in T.REGISTRY[tid].params})
            win._check_all(False)
            self.assertIn("(0)", win.run_btns[1].cget("text"))
            win._check_all(True)
            win.apply_preset("quick")
            self.assertEqual(win.values["roundtrip"]["trials"], 1)
            win.focus_test("kdf")
            win._form_vars["repeats"].set("1")             # edit a setting through the form
            self.assertEqual(win.values["kdf"]["repeats"], "1")
            win.run_ids(["kdf", "capacity"])
            t0 = time.time()
            while win._running and time.time() - t0 < 120:
                app.update()
                time.sleep(0.05)
            self.assertFalse(win._running)
            self.assertEqual(win.results["kdf"].status, "PASS")
            self.assertEqual(win.results["kdf"].params["repeats"], 1)
            self.assertEqual(win.results["capacity"].status, "PASS")
            self.assertEqual(win.res.set("kdf", "status"), "PASS")
            win._close()
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
