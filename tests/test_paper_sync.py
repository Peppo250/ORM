"""The paper and the data must agree: every number registered in tools/paper_claims.py must appear in paper/main.tex
and equal the value recomputed from its result file.

    python -m unittest tests.test_paper_sync -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import paper_claims   # noqa: E402


class PaperSync(unittest.TestCase):
    def test_all_claims_match(self):
        bad = [c for c in paper_claims.check() if c["status"] != "OK"]
        self.assertEqual(bad, [], "\n".join(f"{c['where']}: {c['paper']} (data: {c['value']}, {c['src']})" for c in bad))

    def test_registry_is_substantial(self):
        self.assertGreaterEqual(len(paper_claims.claims()), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
