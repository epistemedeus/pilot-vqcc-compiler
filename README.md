# pilot-vqcc-compiler

Verifiable quantum circuit compiler and GF(2^12) Reed-Solomon building blocks built on Google Quantum AI's `kickmix` (Qualtran) framework for the Verifiable Quantum Circuit Compilation (VQCC) benchmarks.

## Benchmark I (`invsqrt`): 9.778x Over Google Reference (`v2`)

Compiles the 22-bit fixed-point `1/sqrt(x)` phasing oracle over all `3,133,452` inputs `x in [1, 3,133,452]` within exact relative error tolerance `2^-24 / sqrt(x)`, verified both analytically across all 3,133,452 inputs and on Google's C++20 `kickmix.Simulator` (0 input corruption, 0 dirty ancillas, 0 phase-flip errors).

| Implementation | Qubits (`Q`) | Toffoli-like | Z_POW (L4+) | Cost (`Q * T_eq`) | Score vs Ref | Max Error Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Google Reference | 260 | 7,735 | ~38 | 2,076,774 | 1.000x | < 1.000 |
| Public `b0_a1` | 166 | 3,141 | ~35 | 562,141 | 3.694x | < 1.000 |
| `pilot-vqcc` v1 (`best`) | 102 | 2,026 | 34 | 230,329 | 9.017x | 0.9266 |
| `pilot-vqcc` v1 (`compact`) | 97 | 2,183 | 34 | 234,268 | 8.865x | 0.9408 |
| **`pilot-vqcc` v2 (`best`)** | **96** | **1,987** | **33** | **212,382** | **9.778x** | **0.99235** |
| **`pilot-vqcc` v2 (`compact`)** | **90** | **2,208** | **33** | **218,998** | **9.483x** | **0.97565** |
| **`pilot-vqcc` v2 (`high_margin`)** | **96** | **1,995** | **34** | **213,804** | **9.713x** | **0.96003** |

### Key Techniques

1. **Chebyshev Minimax Degree-2 QROM with Exact All-Delta L-Infinity Polish:** Eliminates the cubic register and entire third multiplication (forward and reverse) while jointly optimizing integer `(a0, a1, a2)` per cell against exact truncated multiplication.
2. **Zero-Scratch Hybrid Controlled-Gidney Adder (`_cadd_gidney_zero_scratch`):** Combines Craig Gidney's in-place 2-Toffoli/bit controlled adder on bits `[0..na-1]` with a 1-Toffoli/bit carry-increment chain on upper bits `[na..n-1]` and a direct CCX top-bit, removing the 20-qubit scratch register at zero extra Toffoli cost.
3. **Tight 1-Bit Borrow-Guard Isolation (`c1`, `c2`) + Optimal Carry-Chain Incrementer (`_inc1`):** Isolates multiplication carries to exact maximum-product widths instead of full register widths.
4. **Reachable-Only Unary-Iteration QROM + Measurement `del_lookup`:** Skips all unreachable addresses `[0, 2^(K-2))` after leading-zero-pair normalization (`384` active entries at `K=9`), saving 128 Toffolis on forward lookup while retaining O(sqrt(N)) measurement-based uncomputation.
5. **Exact Non-Cyclic Zero-Top Barrel Shifts (`_cshift_left_zero_top`):** Uses minimal CSWAP count across active bits only for both normalization and denormalization.
6. **Fractional Guard Bit (`G=1` at `FP=27`) + Unused LSB Trimming (`a1_drop`, `a2_drop`):** Suppresses row-by-row truncation noise without extra Z_POW rotations.

## Benchmark II (`dqi`): Reversible Reed-Solomon `RS(4095, 4025)` over `GF(2^12)` (`t=15`)

- **`dqi_gf2_blocks.py`:** Verified `GF(2^12)` (`0x1053`) zero-ancilla discrepancy dot product (`32/32` exact, `Q=108, Toff=252` for 4 terms) and zero-Toffoli degree-15 Chien-Search Horner evaluator (`32/32` exact, `Q=204, Toff=0`).
- **`dqi_rs_decoder.py`:** Verified end-to-end reversible `RS(15, 11)` decoder (`64/64` 0/1/2-error vectors exact, `Q=40, Toff=89` using `0`-Toffoli `GF(2^m)` linear squaring).
- **`dqi_ribm_full.py` & `dqi_ribm_v2.py`:** Complete competition-scale reversible Sarwate-Shanbhag Reformulated Inversionless Berlekamp-Massey (`riBM`) decoder for `RS(4095, 4025)` over `GF(2^12)` (`t=15, 2t=30`, outputting both `Omega[0..14]` and `Lambda[0..15]` with zero `GF(2^12)` inversions and zero dirty ancillas, verified 200/200 classically and 16/16 on `km.Simulator`):

| Implementation (`RS(4095, 4025)`, `t=15`) | Qubits (`Q`) | Toffoli-like | `Q * Toff` | `Q^2 * Toff` | Reduction vs v1 (`Q*T` / `Q^2*T`) |
|---|---:|---:|---:|---:|---:|
| `riBM v1` (naive state copies) | 35,615 | 376,170 | 13,397,294,550 | 4.77e14 | 1.00x / 1.00x |
| `riBM v2` (in-place CSWAP + reachability pruning) | 15,953 | 313,740 | 5,005,094,220 | 7.98e13 | 2.68x / 5.98x |
| `riBM v2` pebbled (`seg=6`, min-qubit) | 9,292 | 572,550 | 5,320,134,600 | 4.94e13 | 2.52x / 9.65x |
| **`riBM v3` (Zero-History In-Place Invertible Tower `GF((2^3)^4)` Toom-4)** | **1,816** | **229,170** | **416,172,720** | **7.56e11** | **32.19x / 631.3x** |

`dqi_gf2_tower.py` + `dqi_ribm_v3.py` achieve a 42-Toffoli 7-point Toom-4 multiplier over `GF((2^3)^4)` (with 0-Toffoli CNOT basis change from `GF(2^12)[0x1053]`, 156-Toffoli norm-to-`GF(2^3)` inversion, and 0-Toffoli HMR cleanup) plus algebraic zero-history invertibility exploiting `gamma_r != 0`, collapsing peak qubits from 15,953 -> 1,816 (verified 200/200 classically and 32/32 on `km.Simulator`).

## Benchmark III (`dfthcsos`): Select-Swap QROAM Givens-Angle Loader

`dfthcsos_qroam.py` implements auto-tuned Select-Swap QROAM (Low/Kliuchnikov/Schaeffer 2018) with constant-bit pruning and clean measurement-based uncomputation for loading `N` multi-bit Givens-rotation angles (`N=4,096, W=16` benchmark verified 64/64 exact on `km.Simulator`, `0` dirty ancillas):

| `lam` (`2^log_lam`) | Qubits (`Q`) | Toffoli-like | Cost (`Q * Toff`) | Improvement |
|---:|---:|---:|---:|---:|
| 1 (plain QROM v1) | 40 | 8,188 | 327,520 | 1.00x |
| 4 (v1 `v1_exact` cycle) | 80 | 1,162 | 92,960 | 3.52x |
| **4 (v2 `v1_exact` cycle)** | **77** | **1,162** | **89,474** | **3.66x vs plain QROM** |
| **4 (v2 `v1_exact` persistent)** | **77** | **1,216** | **93,632** | **1.17x vs v1 persistent (109,228)** |
| **4 (v2 `structured_df_givens` cycle)** | **72** | **565** | **40,680** | **8.05x vs plain QROM / 2.38x vs v1** |

See [BENCHMARK-COMPARISON-REPORT.md](BENCHMARK-COMPARISON-REPORT.md) and [BUILD-FRICTION-AND-NEXT-RESEARCH-19.md](BUILD-FRICTION-AND-NEXT-RESEARCH-19.md) for full ablations and verification logs.

## Usage

```bash
python invsqrt_v2.py --mode all --shots 512 --export-dir .
python dqi_gf2_tower.py
python dqi_ribm_v3.py
python dfthcsos_qroam_v2.py
pytest -v tests/test_vqcc_v2.py
```
