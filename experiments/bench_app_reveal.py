"""Benchmark: key-only reveal when the noise basis is unknown (desktop app path).

  old = 4 sequential decode_payload calls (gradient/value x geometry off/on), scrypt each time
  new = glc.decode_any (key derived once, each hypothesis tried once)

Writes data/benchmarks/app_reveal_benchmark.json.
    python experiments/bench_app_reveal.py [--reps 3]
"""
import argparse, json, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cryptography.exceptions import InvalidTag
from orm_hbre import glc

KEY = "bench-key-correct"


def old_reveal(png, key):
    for basis, geometry in (("gradient", False), ("value", False), ("value", True), ("gradient", True)):
        try:
            return glc.decode_payload(png, key, basis, geometry=geometry) + (basis,)
        except (InvalidTag, ValueError):
            continue
    raise InvalidTag()


def timed(fn, *a):
    t = time.perf_counter()
    try:
        fn(*a); ok = True
    except InvalidTag:
        ok = False
    return time.perf_counter() - t, ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3); a = ap.parse_args()
    cases = {
        "gradient_128_correct_key": (glc.encode_png(b"m" * 64, KEY, basis="gradient"), KEY),
        "value_128_correct_key": (glc.encode_png(b"m" * 64, KEY, basis="value"), KEY),
        "gradient_128_wrong_key": (glc.encode_png(b"m" * 64, KEY, basis="gradient"), "wrong-key"),
    }
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu": platform.processor(),
           "reps": a.reps, "cases": {}}
    for name, (png, key) in cases.items():
        r = {}
        for label, fn in (("old_4_attempts", old_reveal), ("new_decode_any", glc.decode_any)):
            ts, oks = zip(*(timed(fn, png, key) for _ in range(a.reps)))
            r[label] = {"seconds": [round(t, 3) for t in ts], "median_s": round(statistics.median(ts), 3), "decoded": all(oks)}
        r["speedup_x"] = round(r["old_4_attempts"]["median_s"] / r["new_decode_any"]["median_s"], 2)
        out["cases"][name] = r
        print(name, r, flush=True)
    dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "benchmarks")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "app_reveal_benchmark.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", os.path.join(dst, "app_reveal_benchmark.json"))


if __name__ == "__main__":
    main()
