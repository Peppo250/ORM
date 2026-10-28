"""Exp 12b — CA-HBRE (pixel modification, BC7-safe) capacity at the same sizes, for comparison."""
from glc_common import *
from orm_hbre.procedural import generate_orm
from orm_hbre.pipeline import capacity_report
out = {}
for S in (256, 512, 1024):
    t = time.time(); tex = generate_orm((S, S), seed=42); r = capacity_report(tex, compressor="BC7")
    out[S] = dict(total_bits=r["total_bits"], max_plaintext_B=r["max_plaintext_B"], secs=round(time.time() - t, 1))
    print(f"CA-HBRE BC7 {S}x{S}: raw {r['total_bits']} bits, max plaintext {r['max_plaintext_B']} B  ({time.time()-t:.0f}s)", flush=True)
    save("exp12b_cahbre.json", out)
