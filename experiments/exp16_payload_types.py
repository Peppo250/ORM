"""Exp 16 — real payload types (text, image, audio, binary) with automatic cover sizing, plus multi-cover splitting."""
from glc_common import *
import wave, struct
from PIL import Image
rng = np.random.default_rng(3)
words = "texture normal roughness metallic occlusion procedural noise lattice octave carrier secret message render shader material surface".split()
text = " ".join(rng.choice(words, 900)).encode()
img = np.clip(np.add.outer(np.linspace(0, 200, 64), np.linspace(0, 55, 64))[:, :, None] + rng.normal(0, 6, (64, 64, 3)), 0, 255).astype(np.uint8)
b = io.BytesIO(); Image.fromarray(img).save(b, "PNG"); png_payload = b.getvalue()
t_ = np.arange(4000) / 8000.0; pcm = (8000 * np.sin(2 * np.pi * 440 * t_) + rng.normal(0, 300, t_.size)).astype("<i2")
wb = io.BytesIO(); w = wave.open(wb, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(pcm.tobytes()); w.close()
cases = [("text 5.4 kB (compressible)", text, "msg.txt"), ("PNG image 64x64", png_payload, "photo.png"), ("audio WAV 0.5 s 8 kHz 16-bit", wb.getvalue(), "clip.wav"),
         ("random binary 1 kB", rand_bytes(1000, 1), "blob.bin"), ("20-byte note", b"meet at 9, bridge door", "n.txt"), ("random binary 12 kB", rand_bytes(12000, 2), "k.bin")]
out = {}; basis = "gradient"
for label, data, name in cases:
    t = time.time(); png = g.encode_png(data, "payload-key", name=name, basis=basis); te = time.time() - t
    S = g._from_png(png).shape[0]; t = time.time(); nm, d = g.decode_payload(png, "payload-key", basis); td = time.time() - t
    out[label] = dict(bytes=len(data), cover=S, png_bytes=len(png), ok=bool(d == data and nm == name), enc_s=round(te, 1), dec_s=round(td, 1))
    print(f"{label:30s} {len(data):6d} B -> {S}x{S} cover, PNG {len(png)//1024} kB, round-trip {'OK' if d==data and nm==name else 'FAIL'}  enc {te:.1f}s dec {td:.1f}s", flush=True)
    save("exp16_payload_types.json", out)
big = rand_bytes(45000, 9); t = time.time(); pngs = g.encode_multi(big, "multi-key", "big.bin", basis=basis, max_size=512); te = time.time() - t
t = time.time(); nm, d = g.decode_multi(pngs[::-1], "multi-key", basis); td = time.time() - t
out["multi 45 kB"] = dict(bytes=len(big), covers=len(pngs), sizes=[g._from_png(p).shape[0] for p in pngs], ok=bool(d == big), enc_s=round(te), dec_s=round(td))
print(f"multi-cover 45 kB -> {len(pngs)} covers {[g._from_png(p).shape[0] for p in pngs]}  reversed-order decode {'OK' if d==big else 'FAIL'}  enc {te:.0f}s dec {td:.0f}s")
save("exp16_payload_types.json", out)
