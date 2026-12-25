# pilot-vqcc-compiler

Verifiable quantum circuit compiler and GF(2^12) Reed-Solomon building blocks built on Google Quantum AI's `kickmix` (Qualtran) framework for the Verifiable Quantum Circuit Compilation (VQCC) benchmarks.

## Benchmark I (`invsqrt`): 9.017x Over Google Reference

Compiles the 22-bit fixed-point `1/sqrt(x)` phasing oracle over all `3,133,452` inputs `x in [1, 3,133,452]` within exact relative error tolerance `2^-24 / sqrt(x)`, verified both analytically across all 3,133,452 inputs and on Google's C++20 `kickmix.Simulator` (0 input corruption, 0 dirty ancillas, 0 phase-flip errors).

| Implementation | Qubits (`Q`) | Toffoli-like | Z_POW (L4+) | Cost (`Q * T_eq`) | Score vs Ref | Max Error Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Google Reference | 260 | 7,735 | ~38 | 2,076,774 | 1.000x | < 1.000 |
| Public `b0_a1` | 166 | 3,141 | ~35 | 562,141 | 3.694x | < 1.000 |
| **`pilot-vqcc` (`best`)** | **102** | **2,026** | **34** | **230,329** | **9.017x** | **0.9266** |
| **`pilot-vqcc` (`compact`)** | **97** | **2,183** | **34** | **234,268** | **8.865x** | **0.9408** |

### Key Techniques

1. **Chebyshev Minimax Degree-2 QROM with Exact All-Delta L-Infinity Polish:** Eliminates the cubic register and entire third multiplication (forward and reverse) while jointly optimizing integer `(a0, a1, a2)` per cell against exact truncated multiplication.
2. **Zero-Scratch Hybrid Controlled-Gidney Adder (`_cadd_gidney_zero_scratch`):** Combines Craig Gidney's in-place 2-Toffoli/bit controlled adder on bits `[0..na-1]` with a 1-Toffoli/bit carry-increment chain on upper bits `[na..n-1]` and a direct CCX top-bit, removing the 20-qubit scratch register at zero extra Toffoli cost.
3. **Tight 1-Bit Borrow-Guard Isolation (`c1`, `c2`) + Optimal Carry-Chain Incrementer (`_inc1`):** Isolates multiplication carries to exact maximum-product widths instead of full register widths.
4. **Reachable-Only Unary-Iteration QROM + Measurement `del_lookup`:** Skips all unreachable addresses `[0, 2^(K-2))` after leading-zero-pair normalization (`384` active entries at `K=9`), saving 128 Toffolis on forward lookup while retaining O(sqrt(N)) measurement-based uncomputation.
5. **Exact Non-Cyclic Zero-Top Barrel Shifts (`_cshift_left_zero_top`):** Uses minimal CSWAP count across active bits only for both normalization and denormalization.
6. **Fractional Guard Bit (`G=1` at `FP=27`) + Unused LSB Trimming (`a1_drop`, `a2_drop`):** Suppresses row-by-row truncation noise without extra Z_POW rotations.

## Benchmark II (`dqi`): GF(2^12) Reed-Solomon Primitives

`dqi_gf2_blocks.py` provides verified reversible finite-field building blocks over `GF(2^12)` (`0x1053`, standard for `RS(4095, 4025)`, `t=15`):

- **Zero-Ancilla Discrepancy Dot Product (`build_gf2_dot_product`):** Verified 32/32 exact on `km.Simulator` (`Q=108, Toff=252` for 4 terms).
- **Zero-Toffoli Degree-15 Chien-Search Horner Evaluator (`build_chien_horner_eval`):** Verified 32/32 exact on `km.Simulator` (`Q=204, Toff=0`).

## Usage

```bash
python invsqrt_compiler.py --mode best --shots 256 --export invsqrt_best.km
python invsqrt_compiler.py --mode compact --shots 256 --export invsqrt_compact.km
python dqi_gf2_blocks.py
```
