#!/usr/bin/env python3
"""E8 lattice-codebook weight quantizer for Linear layers (prototype, numpy only).

Scheme (QuIP#/CQ family): rotate each row's input dimension with a signed block Hadamard R = H D,
split rotated rows into 8-dim vectors, and code every vector with the index of the nearest point of a
fixed E8 codebook of 2^k points (k = 8, 12, 16 -> 1, 1.5, 2 bits/weight), plus one fp16 scale per
Hadamard block. Inference computes y = W_hat' (R x), so weights are never de-rotated.

    python e8_quantize.py --demo --k 16 --out /tmp/e8      # synthetic LLM-like layers + .e8w/.e8t files
    python e8_quantize.py --torch-ckpt yolox_nano.pth ...   # 1x1 convs of a checkpoint as Linear layers
"""
import argparse, struct, sys, time
from pathlib import Path
import numpy as np

MAGIC = b"E8W1"


# ---------------------------------------------------------------- codebook ----------------
def e8_points_doubled(max_norm2):
    """All E8 points with squared norm <= max_norm2, in doubled coordinates (int8, exact).

    E8 = D8 u (D8 + 1/2): doubled coords are all even or all odd, and their sum is 0 mod 4."""
    lim = 2 * int(np.floor(np.sqrt(max_norm2)))
    out = []
    for parity in (0, 1):
        vals = np.array([v for v in range(-lim - 1, lim + 2) if v % 2 == parity and v * v <= 4 * max_norm2], np.int8)
        grid = np.stack(np.meshgrid(*([vals] * 8), indexing="ij"), -1).reshape(-1, 8)
        g = grid.astype(np.int32)
        keep = ((g.sum(1) % 4) == 0) & ((g * g).sum(1) <= 4 * max_norm2)
        out.append(grid[keep])
    return np.concatenate(out)


def build_codebook(k):
    """First 2^k E8 points ordered by (norm, lexicographic); fixed, data-independent."""
    need = 1 << k
    max_norm2 = {8: 4, 12: 6, 16: 12}[k]
    pts = e8_points_doubled(max_norm2)
    n2 = (pts.astype(np.int32) ** 2).sum(1)
    order = np.lexsort(tuple(pts[:, i] for i in range(7, -1, -1)) + (n2,))
    cb = pts[order][:need]
    assert len(cb) == need, (k, len(cb))
    return np.ascontiguousarray(cb)


def keys_of(doubled):
    """Injective int64 key for doubled coords in [-8, 7]."""
    d = doubled.astype(np.int64) + 8
    return (d << (4 * np.arange(8, dtype=np.int64))).sum(1)


# ---------------------------------------------------------------- nearest point -----------
def _nearest_d8(x):
    r = np.rint(x)
    odd = (r.sum(1) % 2) != 0
    if odd.any():
        rows = np.nonzero(odd)[0]
        err = x[rows] - r[rows]
        j = np.abs(err).argmax(1)
        r[rows, j] += np.where(err[np.arange(len(rows)), j] >= 0, 1.0, -1.0)
    return r


def nearest_e8(x):
    """Conway-Sloane closest point in E8 for rows of x (real coords); returns doubled int coords."""
    a = _nearest_d8(x)
    b = _nearest_d8(x - 0.5) + 0.5
    pick_b = ((x - b) ** 2).sum(1) < ((x - a) ** 2).sum(1)
    return np.rint(2 * np.where(pick_b[:, None], b, a)).astype(np.int8)


class Codebook:
    def __init__(self, k):
        self.k = k
        self.cb = build_codebook(k)
        self.cbf = self.cb.astype(np.float32) * 0.5
        self.cbn = (self.cbf ** 2).sum(1)
        keys = keys_of(self.cb)
        self.order = np.argsort(keys)
        self.skeys = keys[self.order]

    def brute(self, v, chunk=4096):
        out = np.empty(len(v), np.int64)
        for i in range(0, len(v), chunk):
            blk = v[i:i + chunk]
            out[i:i + chunk] = (self.cbn[None, :] - 2.0 * blk @ self.cbf.T).argmin(1)
        return out

    def encode(self, v):
        """Nearest codebook index per 8-dim row. Lattice fast path; brute force for points outside the core."""
        v = np.ascontiguousarray(v, np.float32)
        if self.k < 16:
            return self.brute(v), 0
        d = nearest_e8(v)
        inrange = (np.abs(d.astype(np.int32)) <= 7).all(1)
        idx = np.full(len(v), -1, np.int64)
        kk = keys_of(np.clip(d, -8, 7))
        pos = np.clip(np.searchsorted(self.skeys, kk), 0, len(self.skeys) - 1)
        hit = inrange & (self.skeys[pos] == kk)
        idx[hit] = self.order[pos[hit]]
        miss = ~hit
        if miss.any():
            idx[miss] = self.brute(v[miss])
        return idx, int(miss.sum())


# ---------------------------------------------------------------- rotation ----------------
def sylvester(n):
    h = np.ones((1, 1), np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def rotate_rows(w, signs, blk):
    """W' = W D H blockwise along the input dim (orthogonal: W' (H D x) = W x)."""
    o, i = w.shape
    h = sylvester(blk)
    return ((w * signs[None, :]).reshape(o, i // blk, blk) @ h).reshape(o, i)


def rotate_vec(x, signs, blk):
    h = sylvester(blk)
    lead = x.shape[:-1]
    return ((x * signs).reshape(*lead, -1, blk) @ h).reshape(*lead, -1)


# ---------------------------------------------------------------- quantize ----------------
def quantize(w, k, blk=128, seed=0, alpha_grid=None):
    """Returns dict with codes, fp16 block scales, signs and the dequantized rotated weight."""
    o, i = w.shape
    assert i % blk == 0 and blk % 8 == 0, (w.shape, blk)
    cb = Codebook(k)
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, i).astype(np.float64) * 2 - 1
    wr = rotate_rows(w.astype(np.float64), signs, blk)
    nb = i // blk
    rms = np.sqrt((wr.reshape(o, nb, blk) ** 2).mean(2)) + 1e-12      # per block
    target = np.sqrt(cb.cbn.mean() / 8.0)                               # codebook per-coordinate RMS
    if alpha_grid is None:
        alpha_grid = np.linspace(0.35, 1.6, 26)
    # one global multiplier per tensor, picked on a row subsample
    sub = rng.choice(o, size=min(o, 64), replace=False)
    best = None
    for a in alpha_grid:
        s = (rms[sub] / target * a)[:, :, None]
        v = (wr[sub].reshape(len(sub), nb, blk) / s).reshape(-1, 8)
        idx, _ = cb.encode(v)
        rec = cb.cbf[idx].reshape(len(sub), nb, blk) * s
        e = ((rec - wr[sub].reshape(len(sub), nb, blk)) ** 2).sum()
        if best is None or e < best[0]:
            best = (e, a)
    alpha = best[1]
    scale16 = (rms / target * alpha).astype(np.float16)
    s = scale16.astype(np.float64)[:, :, None]
    v = (wr.reshape(o, nb, blk) / s).reshape(-1, 8)
    idx, escapes = cb.encode(v)
    wq_rot = (cb.cbf[idx].reshape(o, nb, blk) * s).reshape(o, i)
    return dict(k=k, blk=blk, cb=cb.cb, codes=idx.astype(np.uint32), scale16=scale16, signs=signs.astype(np.int8),
                wq_rot=wq_rot, alpha=alpha, escapes=escapes)


def rtn_groupwise(w, bits, group=128, rotate=False, seed=0, blk=128):
    """Asymmetric round-to-nearest with fp16 scale+zero per group (baseline). Returns de-rotated W_hat."""
    o, i = w.shape
    signs = np.random.default_rng(seed).integers(0, 2, i).astype(np.float64) * 2 - 1
    x = rotate_rows(w.astype(np.float64), signs, blk) if rotate else w.astype(np.float64)
    g = x.reshape(o, i // group, group)
    lo, hi = g.min(2, keepdims=True), g.max(2, keepdims=True)
    qmax = 2 ** bits - 1
    sc = np.maximum((hi - lo) / qmax, 1e-12)
    q = np.clip(np.rint((g - lo) / sc), 0, qmax) * sc + lo
    q = q.reshape(o, i)
    if rotate:
        h = sylvester(blk)
        q = ((q.reshape(o, i // blk, blk) @ h.T).reshape(o, i)) * signs[None, :]
    return q


def dequant_unrotated(qd):
    """W_hat in the original basis: W_hat = W_hat' R (R = H D, H symmetric)."""
    o, i = qd["wq_rot"].shape
    blk = qd["blk"]
    h = sylvester(blk)
    return ((qd["wq_rot"].reshape(o, i // blk, blk) @ h.T).reshape(o, i)) * qd["signs"].astype(np.float64)[None, :]


# ---------------------------------------------------------------- files -------------------
def pack_codes(codes, k):
    """LSB-first bitstream, k bits per code, padded with 4 zero bytes for unaligned 32-bit reads."""
    n = len(codes)
    nbits = n * k
    buf = np.zeros((nbits + 7) // 8 + 4, np.uint8)
    bits = ((codes[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(np.uint8).reshape(-1)
    packed = np.packbits(bits, bitorder="little")
    buf[: len(packed)] = packed
    return buf


def write_e8w(path, qd):
    o, i = qd["wq_rot"].shape
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<5i", o, i, qd["blk"], qd["k"], len(qd["cb"])))
        f.write(qd["cb"].astype(np.int8).tobytes())
        f.write(qd["signs"].astype(np.int8).tobytes())
        f.write(qd["scale16"].astype("<f2").tobytes())
        f.write(pack_codes(qd["codes"], qd["k"]).tobytes())


def write_e8t(path, x, y_ref, y_fp):
    with open(path, "wb") as f:
        f.write(struct.pack("<3i", x.shape[0], x.shape[1], y_ref.shape[1]))
        for a in (x, y_ref, y_fp):
            f.write(np.ascontiguousarray(a, np.float32).tobytes())


# ---------------------------------------------------------------- evaluation --------------
def rel_err(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def evaluate_layer(name, w, x, ks, out_dir=None, blk=128):
    y = x @ w.T
    rows = []
    for k in ks:
        t = time.time()
        qd = quantize(w, k, blk)
        what = dequant_unrotated(qd)
        y_ref = rotate_vec(x, qd["signs"].astype(np.float64), blk) @ qd["wq_rot"].T   # what the kernel computes
        assert rel_err(y_ref, x @ what.T) < 1e-9, "rotation algebra mismatch"
        bpw = k / 8 + 16 / blk
        rows.append((name, f"E8 k={k}", bpw, rel_err(what, w), rel_err(x @ what.T, y), qd["escapes"], time.time() - t))
        if out_dir is not None:
            write_e8w(Path(out_dir) / f"{name}_k{k}.e8w", qd)
            write_e8t(Path(out_dir) / f"{name}_k{k}.e8t", x[:8], y_ref[:8], y[:8])
    for bits in (2, 3, 4):
        for rot in (False, True):
            what = rtn_groupwise(w, bits, 128, rot)
            rows.append((name, f"RTN int{bits} g128{' +rot' if rot else ''}", bits + 32 / 128,
                         rel_err(what, w), rel_err(x @ what.T, y), 0, 0.0))
    return rows


def llm_like(o, i, rng, outlier_frac=0.01):
    """Gaussian weights with a few heavy input channels and inputs with outlier channels (LLM-like)."""
    w = rng.standard_normal((o, i)) * 0.02
    hot = rng.choice(i, max(1, int(i * outlier_frac)), replace=False)
    w[:, hot] *= 8.0
    x = rng.standard_normal((64, i))
    x[:, rng.choice(i, max(1, int(i * outlier_frac)), replace=False)] *= 20.0
    return w, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic LLM-like layers")
    ap.add_argument("--torch-ckpt", help="checkpoint whose 1x1 convs (Cin % 128 == 0) are treated as Linear")
    ap.add_argument("--k", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--blk", type=int, default=128)
    ap.add_argument("--out", help="directory for .e8w/.e8t files consumed by e8_test")
    a = ap.parse_args()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    if a.demo:
        for name, (o, i) in {"q_proj_896": (896, 896), "up_proj_4864x896": (4864, 896), "down_proj_896x4864": (896, 4864)}.items():
            w, x = llm_like(o, i, rng)
            rows += evaluate_layer(name, w, x, a.k, a.out, a.blk)
    if a.torch_ckpt:
        import torch
        sd = torch.load(a.torch_ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        for n, t in sd.items():
            if t.dim() == 4 and t.shape[2:] == (1, 1) and t.shape[1] % a.blk == 0 and t.shape[0] >= 64:
                w = t[:, :, 0, 0].double().numpy()
                x = np.abs(rng.standard_normal((64, w.shape[1])))            # post-SiLU-like, non-negative
                rows += evaluate_layer(n.replace(".", "_"), w, x, a.k, a.out, a.blk)
    if not rows:
        ap.error("pass --demo and/or --torch-ckpt")
    print(f"{'layer':<40} {'method':<20} {'bpw':>6} {'relErr(W)':>10} {'relErr(Wx)':>11} {'esc':>5} {'sec':>6}")
    for r in rows:
        print(f"{r[0]:<40} {r[1]:<20} {r[2]:>6.3f} {r[3]:>10.4f} {r[4]:>11.4f} {r[5]:>5d} {r[6]:>6.1f}")


if __name__ == "__main__":
    sys.exit(main())
