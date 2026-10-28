"""Exp 29 — generator-mismatch limit.  GLC hides among samples of ITS generator.  If the warden's notion of 'honest ORM texture' is a different
generator, the stego (and even our honest covers) are trivially separable.  Corrected AUC (GBM/RF), 256 px, N=100+100:
 A: GLC gradient honest covers  vs  generate_orm (CA-HBRE procedural generator) textures
 B: GLC gradient stego          vs  generate_orm textures
 C: GLC gradient honest covers  vs  GLC value-noise honest covers"""
from exp13_steganalysis import *
from orm_hbre.procedural import generate_orm
N, S = 100, 256; t = time.time()
def orm(i): r = generate_orm((S, S), seed=90000 + i).as_rgb_uint8(); return r[:, :, 0], r[:, :, 1]
def stego_g(i):
    rng = np.random.default_rng(91000 + i); mx = g.capacity(S, "gradient")["max_container_bytes"]; c = g.pack_container(rng.integers(0, 256, mx - 2, dtype=np.uint8).tobytes(), "", False)
    key = f"m{i}"; rgb = g._encode_attempt(c, key, g._master(key), int(rng.integers(0, 1 << 16)), S, "gradient"); return rgb[:, :, 0], rgb[:, :, 1]
def run(name, A, B):
    X = [feats(a) + feats(b) for a, b in (A(i) for i in range(N))] + [feats(a) + feats(b) for a, b in (B(i) for i in range(N))]; Y = [0] * N + [1] * N
    r = auc_report(np.array(X), np.array(Y)); print(name, r, flush=True); return r
out = {"A_glc_cover_vs_generate_orm": run("A glc honest vs generate_orm", lambda i: cover_imgs(S, "gradient", np.random.default_rng(92000 + i)), orm),
       "B_glc_stego_vs_generate_orm": run("B glc stego vs generate_orm", stego_g, orm),
       "C_gradient_cover_vs_value_cover": run("C gradient cover vs value cover", lambda i: cover_imgs(S, "gradient", np.random.default_rng(93000 + i)), lambda i: cover_imgs(S, "value", np.random.default_rng(94000 + i)))}
save("exp29_generator_mismatch.json", out); print(f"{time.time()-t:.0f}s")
