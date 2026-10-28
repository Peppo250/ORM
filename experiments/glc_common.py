import sys, os, io, time, json, tempfile
try: import resource
except ImportError: resource = None   # Windows
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cryptography.exceptions import InvalidTag
import orm_hbre.glc as g
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_glc")
os.makedirs(RES, exist_ok=True)
def save(name, obj): json.dump(obj, open(os.path.join(RES, name), "w"), indent=1, default=float)
TMP = os.environ.get("GLC_TMP", tempfile.gettempdir())   # scratch datasets / caches (/tmp on Linux)
def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else -1
def rand_bytes(n, seed): return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()
def full_attempts(container, key, size, basis):
    """Encode like glc._encode_container but report how many counters were needed."""
    master = g._master(key)
    for ctr in range(g.MAX_ATTEMPTS):
        rgb = g._encode_attempt(container, key, master, ctr, size, basis)
        png = g._to_png(rgb)
        try:
            if g._decode_attempt(g._from_png(png), key, master, ctr, size, basis) == container:
                return png, ctr + 1
        except InvalidTag:
            pass
    return None, g.MAX_ATTEMPTS
