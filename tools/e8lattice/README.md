# E8 lattice-codebook Linear (prototype)

Weight-only vector quantization for the Linear / 1x1-conv layers of an on-device VLM or LLM, in the
QuIP# / Cactus Quants family: rotate each weight row's input dimension with a signed block Hadamard
`R = H D`, cut the rotated row into 8-dim vectors, and store each vector as the index of the nearest point
of a fixed E8 codebook. One fp16 scale per Hadamard block. Inference rotates the activation once
(`x' = H D x`, O(n log n)) and decodes codes on the fly, so weights are never de-rotated.

| k (code bits / 8 weights) | bits/weight incl. scales (blk 128) | codebook (shared, all layers) |
|---|---|---|
| 8  | 1.125 | 256 points (norm² ≤ 4), 2 KB |
| 12 | 1.625 | 4096 points (norm² ≤ 6), 32 KB |
| 16 | 2.125 | 65536 points (norm² ≤ 12, 8655 of the norm-12 shell), 512 KB |

Standalone: no MNN dependency yet, and nothing here is compiled into the MNN library.

## Files

- `e8_quantize.py`: numpy quantizer. Builds the codebooks, uses the Conway–Sloane closest point for E8 with
  brute-force fallback for points outside the codebook, and runs RTN int2/3/4 g128 baselines with and without
  rotation. Writes `.e8w` (weights) and `.e8t` (test vectors).
- `E8Linear.{hpp,cpp}`: C++11 decode + GEMV/GEMM (scalar, `-fno-rtti -fno-exceptions`, no global objects).
- `e8_test.cpp`: correctness gate against the numpy reference, plus single-thread latency vs fp32 and int4-g128 GEMV.

```bash
python3 tools/e8lattice/e8_quantize.py --demo --torch-ckpt yolox_nano.pth --out /tmp/e8
cmake -S tools/e8lattice -B build_e8 && cmake --build build_e8
./build_e8/e8_test /tmp/e8/*.e8w
```

## Results so far

Quantization error (`relErr = ‖Ŵ−W‖/‖W‖`, and on outputs `‖Ŵx−Wx‖/‖Wx‖`). The synthetic layers are LLM-shaped:
Gaussian weights with 1% heavy input channels, and inputs with 1% outlier channels.

| layer | E8 k=16 (2.125 bpw) | RTN int2 g128 +rot (2.25) | RTN int3 g128 +rot (3.25) | RTN int2 g128, no rot (2.25) |
|---|---|---|---|---|
| synthetic up_proj 4864×896 (W / Wx) | 0.293 / 0.329 | 0.467 / 0.539 | 0.200 / 0.231 | 0.926 / 1.034 |
| synthetic down_proj 896×4864 | 0.294 / 0.345 | 0.468 / 0.560 | 0.200 / 0.239 | 0.922 / 1.096 |
| YOLOX-Nano head.stems.2 64×256 | 0.300 / 0.302 | 0.496 / 0.456 | 0.214 / 0.205 | 0.746 / 2.515 |
| YOLOX-Nano C3_n4.conv3 256×256 | 0.299 / 0.200 | 0.494 / 0.320 | 0.211 / 0.133 | 0.656 / 0.980 |

E8 at about 2 bits sits between rotated int2 and rotated int3, as the lattice-packing argument predicts.
Rotation alone more than halves RTN int2's error. Weight error is near-constant across layers
(about 0.29–0.30) because the rotation makes every row look Gaussian. On rotated rows with outlier channels,
24–28% of 8-vectors fall outside the k=16 codebook and take the brute-force path. That only costs quantizer
time; the result is still the exact nearest codebook point.

C++ kernel vs numpy reference: relative error about 1e-7 on all 15 layer × k combinations tested (PASS). Latency, from one
x86_64 VM run, 1 thread, `-O3`, scalar code, batch 1 GEMV, median of 7:

| shape | E8 k=16 | E8 k=12 | E8 k=8 | fp32 | int4 g128 | weight bytes E8 k=16 vs fp32 |
|---|---|---|---|---|---|---|
| 4864×896 | 3242 µs | 2674 µs | 2636 µs | 2288 µs | 2822 µs | 1131 KB vs 17024 KB |
| 896×896 | 552 µs | 493 µs | 492 µs | 412 µs | 447 µs | 209 KB vs 3136 KB |

The scalar decoder is compute-bound and is not faster than fp32 on a host with this much memory
bandwidth. The 15× smaller weights only pay off on bandwidth-bound edge decoding, and only with a SIMD
decoder. That is the next step, not a result.

## Next steps toward MNN integration

1. NEON / sdot decoder: keep the k=8 and k=12 codebooks register- or L1-resident and unpack 8 int8 coordinates per
   code. Gate it with `skills/cpu/kernel/correctness-gate.md`, and benchmark on the target ARM board with dimension
   labels, per `skills/cpu/SKILL.md`.
2. Export side: an E8 option next to `transformers/llm/export/utils/hqq_quantizer.py`, using the same
   `quant_bit` / `quant_block` plumbing.
3. Runtime: carry codes + scales as a new weight-quant mode on the low-memory Linear path, rather than as a new op,
   so the existing attention and KV-cache code stays untouched. Follow `skills/add-new-op` only if a new op proves
   unavoidable.
4. Quality: replace the per-tensor scale search with BlockLDLQ / GPTQ-style error feedback, then fine-tune and
   measure task metrics on the actual VLM.
