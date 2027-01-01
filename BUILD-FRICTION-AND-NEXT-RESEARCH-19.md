# Build Friction, Ablation Log, and Next Research Levers (Wave 19)

## 1. Environment, Exact Commits, and Build Friction

- **Host Environment:** Ubuntu Linux x86_64, 4 CPU cores, 15 GiB RAM, Python 3.12.3, `g++ 13.3.0`, `cmake 3.28.3`.
- **Repositories & Versions:**
  - Baseline repository: `pilot-vqcc-compiler` @ `5510ff9` (`main`)
  - Google Qualtran repository: `Qualtran` @ `f559b12` (`main`, shallow clone `--depth 1`)
  - Simulator runtime: `kickmix==1.0.0` (`kickmix-1.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` from PyPI, reports `km.__version__ = '0.1'`), `numpy 2.6.0`, `scipy 1.18.1`, `pytest 9.2.0`.
- **Build Friction Encountered & Resolution:**
  1. **Missing `Python.h` when compiling `Qualtran/kickmix` from source:** Attempting `.venv/bin/pip install --no-build-isolation -e ./Qualtran/kickmix` compiled the C++20 core objects cleanly (`-std=c++20 -O3 -mno-avx`) but failed at `circuit.pybind.cc` with `fatal error: Python.h: No such file or directory` because the VM lacks the `python3.12-dev` system headers (and no root/sudo install was needed).
     - **Resolution:** Installing the official prebuilt `kickmix==1.0.0` manylinux cp312 wheel via `.venv/bin/pip install kickmix` succeeded in ~1 second and exposed the complete C++20 `kickmix` API (`CircuitBuilder`, `Simulator`, `GF2Field`, `OperationStatistics`, `hmr`, `init_and`/`del_and`, `init_lookup`/`del_lookup`, `ixor_gf2_mul`, `gf2_phase_by_product`, `z_pow`, `unary_iteration`). We still inspected `Qualtran/kickmix/src/` directly for exact cost semantics (`operation_statistics.pybind.cc`), `gen_lookup.cc`, `gen_gf_mul.cc`, `gen_iadd.cc`, and `gen_unary_iteration.cc`.
  2. **Missing `ninja` binary:** Initial tool check `which g++ cmake ninja pip3` returned exit code 1 because `ninja` was absent; `kickmix`'s `setup.py` uses `setuptools` directly and does not require `ninja`.
  3. **`kickmix` `del_lookup` hardcoded `h = k // 2` workspace overflow:** Inspecting `Qualtran/kickmix/src/kickmix/py/circuit/subs/lookup.pybind.cc` revealed that `b.del_lookup` only allocates `k` clean workspace qubits while `gen_unlookup` requires `(2^(k//2) - k//2) - w` clean qubits when `w` is narrow. At `k = 12, w = 14` (`dfthcsos` plain QROM `lam = 1`), `2^6 - 6 - 14 = 44 > 12`, causing `b.del_lookup` to throw an out-of-workspace error.
     - **Resolution:** Implemented `del_lookup_opt` / `apply_classical_phase_table_opt` in `dfthcsos_qroam_v2.py` allowing arbitrary `h <= k // 2` and borrowing idle output/bank qubits, cutting `lam = 1` plain QROM cost by `1.82x-1.92x` (`327,520 -> 170,496 / 179,712`) with zero extra qubits.
  4. **`kickmix` has no Hadamard (`H`) gate:** Inspecting `operation_statistics.pybind.cc` confirmed `kickmix` operates purely on computational-basis reversible gates (`X, CX, CCX, SWAP, CSWAP`), diagonal phase gates (`Z, CZ, CCZ, Z_POW`), and destructive X-basis measurement-resets (`HMR`). Therefore phase-gradient addition (`|phi_G>` via `H` + `Z_POW`) cannot be prepared inside `kickmix`; all diagonal phases must be emitted via `Z_POW` directly on computational-basis qubits.

---

## 2. Exact Reproduction Commands

```bash
# 1. Setup isolated venv & install kickmix + dependencies
python3 -m venv --without-pip .venv
pip3 --python .venv/bin/python install --upgrade pip setuptools wheel pybind11==2.12.0 numpy scipy pytest
.venv/bin/pip install kickmix

# 2. Reproduce unmodified v1 baselines
.venv/bin/python pilot-vqcc-compiler/invsqrt_compiler.py --mode best --shots 256
.venv/bin/python pilot-vqcc-compiler/invsqrt_compiler.py --mode compact --shots 256
.venv/bin/python pilot-vqcc-compiler/dfthcsos_qroam.py
.venv/bin/python pilot-vqcc-compiler/dqi_ribm_v2.py

# 3. Run & verify all v2/v3 breakthroughs
.venv/bin/python vqcc-breakthrough-v2/invsqrt_v2.py --mode all --shots 512 --export-dir vqcc-breakthrough-v2
.venv/bin/python vqcc-breakthrough-v2/dqi_gf2_tower.py
.venv/bin/python vqcc-breakthrough-v2/dqi_ribm_v3.py
.venv/bin/python vqcc-breakthrough-v2/dfthcsos_qroam_v2.py

# 4. Run full automated pytest verification suite
.venv/bin/pytest -v vqcc-breakthrough-v2/tests/test_vqcc_v2.py
```

---

## 3. Comprehensive Ablation Summary: What Worked vs What Did Not

### Track I: `invsqrt`

**What worked:**
- **Full `(FP + G)`-bit `a0` sub-LSB loading into `(greg, P_lo)`:** Reduced worst-case relative error ratio on `K=9, FP=27, G=1` from `0.9266 -> 0.8821` at 0 Toffolis and 0 qubits, unlocking `FP=26, G=2` (`Zrot=33` instead of `34`, `-6.82 T_eq`, `-1` `P_lo` qubit, `-8` `P_shift` CSWAPs, `m2_min=5`).
- **Multi-tier borrow-guarded multiplication (`splits=(5, 9)`) + hybrid carry-capped Gidney+Cuccaro adder (`cap=12` / `cap=10`):** Prevented `c_lo + c_hi` from sticking out +10 qubits above `P_hi`, cutting `Q` from `102 -> 96` (`best`) and `97 -> 90` (`compact`) while cutting `Toff` from `2,026 -> 1,987`.
- **Zero-waste pruned QROM + zero-skipping `del_lookup_range` + `x >= 1` leading-zero-pair counter:** Eliminated redundant top-level QROM ancilla, skipped `[0..lo-1]` compile-time zero blocks in reverse phase unlookup (`-8` Toffolis), and dropped pair 0 from `lzp` (`-4` Toffolis).
- **Net result:** `Cost` dropped `230,329.26 -> 212,381.76` (`9.017x -> 9.778x`), and `compact` hit `Q=90, Cost=218,997.90` (`9.483x`, beating v1 `best` at 12 fewer qubits).

**What did NOT beat the champion (and exact measured reasons why):**
- **2-Stage Diagonal Phase Factorization (`a0` phased first & freed, then `-prod1` phased with `s <= 6` collapse):** Successfully slashed `Q` from `102 -> 79` (`-23` qubits) and improved accuracy (`0.8213`), exploiting `delta == 0` for all `s >= 7` (`P2_hi = 6` qubits). However, duplicating `QROM` (`+383` Toff), `P_shift` (`+150` Toff), and `Z_POW` (`34 -> 60`, `+177 T_eq`) pushed `Teq` to `3,008.45`, yielding `Cost = 237,667.55` (`8.738x`), worse than unified `P`.
- **Pebbled Q-collapse (deferring `P_lo_hi` and freeing `(a1r, a2r)` before `P_shift` at `K=8` odd-norm):** Dropped `Q` to `88`, but reloading `(a1r, a2r)` and running extra `mul2` passes pushed `Toff` to `2,873-3,825`, yielding `Cost = 279,461` (`7.431x`).
- **Exact `odd`-normalization (`M in [2^21, 2^22)`, `K=8`, `256` entries):** With 2-tier borrow guard it beat v1 (`Q=95, Toff=2,097, Cost=221,267, 9.386x`), but `odd` shift added `+1` qubit and `+42` CSWAPs and slightly widened `W` (`14` vs `13`), losing to non-odd `K=9, FP=26, G=2` (`9.778x`).
- **Midpoint-centered signed `delta` (`mag = delta - 2^{W-1}`):** Cuts `W` by 1 bit and `a2*u^2` by 4x, but opposite-sign floor truncation bias across `sign = 0` vs `sign = 1` created a ~6-LSB discontinuity at the midpoint (`ratio = 1.028` at `K=8, FP=27` even with bias compensation).
- **Radix-4 Booth recoding on `mul1`:** Verified exact `64/64` on `km.Simulator` and cut unit-multiplier Toffolis by 19.4% (`170 -> 137`) and full-circuit `Toff` to `1,999`, but allocating both `tmp` (`w` qubits) and uncontrolled-adder carries simultaneously increased peak `Q` from `96 -> 107`, yielding `Cost = 238,730.91` (`8.699x`).
- **Degree-1 linear minimax (`D=1`):** Chebyshev bound requires `K = 11` (`odd`-norm, `2,048` entries) or `K = 12` (`3,072` entries); QROM alone costs `2,047` Toffolis (or `Q > 120` with Select-Swap QROAM), losing to `D=2` on `Q * T_eq`.

### Track II: `dqi` (`RS(4095, 4025)`, `t=15`)

**What worked (massive 12.03x breakthrough over v2, 32.19x over v1!):**
- **`GF((2^3)^4)` 7-point Toom-4 multiplier (`42` Toffolis) + 0-Toffoli `HMR` sum uncomputation:** Cut `riBM` cell compute+uncompute cost `3.00x` (`252 -> 84` Toffolis) and immediately cut non-pebbled `v3` Toffolis from `313,740 -> 122,135` (`Cost: 5.005B -> 1.948B`, `2.57x`).
- **Zero-History In-Place Algebraic Invertibility (`gamma_r != 0` invariant):** The decisive algorithmic breakthrough. Instead of storing 30 `delta` arrays (15,953 qubits) or checkpointing them with Bennett pebbling (`Q = 6,801-8,653`), inverting `gamma_new` once per round via our 156-Toffoli Norm-to-`GF(2^3)` tower inverter enables 100% in-place cell updates (`D -> gamma_new * D ^ d0_new * T`) with 0-Toffoli HMR cleanup. Combined with direct `S[0..29]` register reuse (`-360` qubits), backward-reachability freezing, and direct final-round output fusion, peak qubits collapsed from **`15,953 -> 1,816` (`8.78x` fewer!)** while Toffolis stayed at **`229,170`** (still lower than v2's `313,740`!), yielding **`Cost = 416,172,720` (`12.03x` vs v2, `32.19x` vs v1!!)**.

**What did NOT beat the champion:**
- **2-level and recursive tree Bennett pebbling (`seg=3..5`, `tree_f2_l2`, `tree_f3_l2`):** All verified `32/32` exact on `km.Simulator`, reaching `Cost = 1.96B` (`2-level seg=5`, `Q=8,653`) and `Cost = 1.55B` (DP-optimal 4-segment `[0, 10, 17, 23, 30]`, `Q ~ 7,066`), but all were crushed by **3.7x-4.7x** by zero-history algebraic invertibility (`Q=1,816, Cost=416.2M`).

### Track III: `dfthcsos` (Select-Swap QROAM, `N=4,096, W=16`)

**What worked:**
- **Zero-extra-bank persistent Select-Swap QROAM (direct HMR on `banks[1..lam-1]`):** Reusing `act_out` as `banks[0]` eliminated an entire `w_eff`-qubit bank (`-17` qubits total with idle-bit borrowing + top-level ancilla removal), cutting persistent-load cost by `1.153x` on 100% random full-rank 16-bit tables (`119,748 -> 103,870`) and `1.167x` on `v1_exact` (`109,228 -> 93,632`).
- **Custom optimal-`h` `del_lookup_opt`:** Fixed `kickmix`'s `lam=1` workspace crash, cutting `lam=1` plain QROM cost from `327,520 -> 170,496 / 179,712`.
- **Direct-HMR `skip_rev_swap=True` at `lam >= 8`:** Eliminated the entire reverse swap network (`-19` to `-146` Toffolis at `lam = 8, 16`).
- **Affine GF(2) column-rank compression + 100%-redundant address-bit dropping + subtree-pruned binary-tree QROM:** On realistic Double-Factorized Givens tables (`structured_df_givens`), slashed cycle cost from `96,944 -> 40,680` (`2.383x` vs v1, `8.051x` vs plain QROM) and persistent cost from `114,464 -> 41,328` (`2.770x` vs v1).

**What did NOT beat the champion:**
- **Bit-sliced QROAM (`S = 2` slices of `W/2` bits):** Invariant `(lam * W/S) * (S * N/lam) = W * N` means slicing increases `addr + out` overhead without lowering `Q_banks * T_qrom`.
- **Gray-code address ordering inside prefix-tree `unary_iteration`:** Because `UnaryIterationCursor` tears down and rebuilds all levels below the highest changed bit, Gray-code ordering incurs ~2x more `init_and` gates than standard binary order (which achieves the exact `2^k - 1` tree minimum).

---

## 4. Concrete Next Research Levers to Break `> 40x` Geometric Mean

1. **`invsqrt` (Breaking `10x -> 25x-40x+`, `Cost < 80,000`):**
   - **Carry-Free / Sub-Quadratic Multiplication via Exact Rounding Control:** In our `invsqrt_v2` profile, `mul1 + mul2` still accounts for ~60% of Toffolis (`~1,150`) and `a1r + a2r + P_lo` for 52 of 96 qubits. Two high-leverage directions remain:
     1. **Non-Power-of-Two / Piecewise-Custom `Z_POW` Basis (Arbitrary-Angle `Z_POW` Synthesis):** Because `kickmix` charges `6.82` for ANY L4+ `Z_POW` angle (not just powers of 2!), replacing the 36-bit binary `P_act` barrel-shift (`220` CSWAPs + `10` `P_hi` qubits + `33` `Z_POW`s = `445 T_eq`) with a **compact non-binary or mixed-radix phase encoding** (or an exact 2-level `s`-exponent decoder that eliminates `P_hi` during `mul1`) could cut both `Q` by ~12 qubits and `T_eq` by ~150-200.
     2. **Streaming / Low-Ancilla Booth or Karatsuba Integer Multiplication (`Q <= 75, Toff <= 1,400`):** Designing a 0-extra-peak-qubit Radix-4 Booth step where `tmp` reuses `P_hi` qubits (or runs on `K=10` where `w_a1 = 16`, `w_a2 = 5`, `Q = 86`) alongside exact `FP = 25` rounding (fixing the `popcount(delta)` scatter via a 1-bit per-row carry-save rounding bias) would drop `Zrot -> 32`, `Q -> ~75-82`, and `Toff -> ~1,400`, pushing `invsqrt` past `18x-20x`.
     3. **Exact Piecewise Degree-3 at `K = 6` (`64` entries) with Pebbled Single-Register Horner Evaluation:** With only `64` entries (`63` Toffolis per QROM!), reloading coefficients is nearly free, enabling sequential Horner evaluation `P = ((a3*d + a2)*d + a1)*d + a0` where ONLY one coefficient register is ever alive at a time (`Q ~ 60-65`).
2. **`dqi` (Pushing `416M` -> `< 150M`, `> 33x` over v2, `> 90x` over v1!):**
   - **Algebraic-Geometry / Chudnovsky-Chudnovsky Bilinear `GF(2^12)` Multiplier (`38-40` Toffolis vs `42`):** Further reduces all inner-loop multiplications by ~5-10% with 0 extra qubits.
   - **In-Place Uncomputation of `saved_d0s` / `k_reg` & Round-0 Constant Folding Inside In-Place Invertible `riBM`:** Folding `gamma_0 = 1` and `delta_0[3t] = 1` in round 0 saves another ~1,500 Toffolis, and integrating the **0-Toffoli linear Chien search + Forney error evaluator** directly in tower `GF((2^3)^4)` (reusing the exact same `156`-Toffoli norm-inversion primitive for Forney division!) completes the full end-to-end RS(4095, 4025) quantum decoder under ~2,000 qubits.
   - **Eliminating Reverse-Pass Multiplications via Unitary `riBM` Compression / Half-Width `theta` Pruning:** In late rounds `r > t`, `deg(Lambda) <= t` and `deg(Omega) < t` imply `theta` only needs `<= 2t + 1` slots even earlier, cutting another ~15% of cell updates and ~150 qubits.
3. **`dfthcsos` (Pushing Generic `< 80,000` and Structured `< 20,000`):**
   - **Real FeMoCo / P450 Double-Factorized Givens Angle Integration:** Combine our `dfthcsos_qroam_v2.py` loader with **delta-encoded / quantized Givens angle tables** and **parallel phase-gradient / Hamming-weight phasing** across orbital pairs that share identical Givens angles within each leaf tensor (cutting `Z_POW` count by `O(log M)` per leaf!).
   - **Dirty-Ancilla Select-Swap Inside Full Hamiltonian Simulation:** When `dfthcsos_qroam_v2` runs inside a full electronic-structure walk operator (where `N_orb ~ 100+` system qubits are idle during angle loading!), borrowing those system qubits as dirty Select-Swap banks (`Low-Kliuchnikov-Schaeffer 2018`) drops incremental QROAM qubit overhead to `0`, unlocking `lam = 16-32` (`Toff ~ 400-580`, > `15x` speedup!).
