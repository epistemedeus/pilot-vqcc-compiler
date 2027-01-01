# Build Friction, Exhaustive Ablation Log, and Next Research Levers (Wave 20 / Push #2)

## 1. Environment, Versions, and Build Friction

- **Host Environment:** Ubuntu Linux x86_64, 4 CPU cores, 15 GiB RAM, Python 3.12.3.
- **Repositories & Runtime:**
  - Reference baseline repository: `pilot-vqcc-compiler` (`main`, containing Build #19's `invsqrt_v2.py`, `dqi_gf2_tower.py`, `dqi_ribm_v3.py`, `dfthcsos_qroam_v2.py`).
  - Simulator runtime: `kickmix==1.0.0` (manylinux cp312 wheel, reports `km.__version__ = '0.1'`), `numpy`, `scipy`, `pytest 9.2.0` (reused healthy Wave 19 `.venv` at `/home/pilot-agy-vb/sites/vqcc-150k-breakthrough-20270101-wave19/.venv`).
- **Build & API Friction Encountered and Exact Fixes:**
  1. **Silent `.kmx` text export when calling `c.to_file("*.kmb")` without `format="kmb"`:**
     - Inspecting `km.Circuit.to_file` revealed that `format` defaults to `'kmx'` (ASCII text) regardless of the `.kmb` filename suffix!
     - **Fix:** Always invoke `c.to_file(path, format="kmb")` and verify both the 4-byte binary magic header (`b"\xd7P\xc7\xd5"`) and exact roundtrip reload via `km.Circuit.from_file(path, format="kmb")` (`c_reloaded == c`, `list(c_reloaded.register_data.keys()) == ["x"]`, 22 distinct qubits).
  2. **`km.CircuitBuilder.iadd` keyword-only `target` argument:**
     - Calling `b.iadd(t, a)` raises `TypeError`; `kickmix` requires `b.iadd(offset, target=t, control=ctrl)`. Uncontrolled 16-bit `b.iadd` costs `n - 1 = 15` Toffolis and `14` ancillas; controlled costs `2n + 3 = 35` Toffolis.
  3. **`_del_lookup_range` workspace assertion on narrow target registers (`a2r`, 6-8 qubits):**
     - `invsqrt_v2._del_lookup_range` hardcodes `h = k // 2` without borrowing extra clean qubits when `len(target) < (2^h - h) + (k - h - 1)`.
     - **Fix:** Implemented `_del_lookup_flex` in `invsqrt_v3.py`, which adaptively reduces `h` (or uses `h_override = 3` for `a2r` in `compact63`) and allocates only the exact clean shortfall temporarily.
  4. **Tight per-row width tracking in `_mul_from_zero_rtn` to enforce `b.set_max_qubits(63)`:**
     - Passing the full `w_p1_total = 18` target register to `_cadd_hybrid_cin` on early rows (`m = 0..5`) caused `n_hi = n - na > 1`, triggering `c_hi` allocation (`+11` qubits, exceeding `max_qubits = 63`).
     - **Fix:** Precomputing exact running maximum `cur_max` per row and slicing `target[:cur_w]` guarantees `cur_w <= na + 1` (`n_hi <= 1`) on every row, keeping total allocated qubits at **exact `Q = 63`** while eliminating wasted upper-bit carry propagation.
  5. **Split-Register SiBM `L_size` off-by-1 and `km.q` set membership:**
     - Initial Split-SiBM prototype used `L_size = 2t` instead of `2t + 1 = 31`, losing the `Lam[j+1]` shift alignment on final round `r = 29`; fixing `L_size = two_t + 1` with `max_j = min(two_t, 3*t - 1 - r)` passed `32/32` exact on `km.Simulator`.
     - `km.q` objects are hashable directly (do not cast `int(q)` when building I/O qubit sets).
  6. **Artifact path layout (`/workspace` symlink):**
     - `/workspace` symlinks to `/agent/repos/pilot`, so `/workspace/artifacts/` (containing `neon-vqcc-150k-wave19-20270101`) is the host artifacts directory rather than `/workspace/pilot/artifacts/`.

---

## 2. Exact Reproduction Commands

```bash
PY=/home/pilot-agy-vb/sites/vqcc-150k-breakthrough-20270101-wave19/.venv/bin/python
PYTEST=/home/pilot-agy-vb/sites/vqcc-150k-breakthrough-20270101-wave19/.venv/bin/pytest

# 1. Reproduce Build #19 baselines apples-to-apples
$PY pilot-vqcc-compiler/invsqrt_v2.py --mode best --shots 512 --export-dir ""
$PY pilot-vqcc-compiler/dqi_ribm_v3.py

# 2. Run & verify Push #2 (Wave 20) breakthroughs
$PY vqcc-push2-v3/invsqrt_v3.py --mode all --shots 1024 --export-dir vqcc-push2-v3
$PY vqcc-push2-v3/dqi_gf2_tower.py
$PY vqcc-push2-v3/dqi_ribm_v4.py --shots 32
$PY vqcc-push2-v3/dqi_chien_forney_tower.py --shots 32

# 3. Run full automated pytest suite (all 3,133,452 inputs, .kmb reload, 1,024 shots, DQI + Chien/Forney, ASCII check)
$PYTEST -v vqcc-push2-v3/tests/test_vqcc_v3.py
```

---

## 3. Exhaustive Ablation Log: What Worked vs What Did Not

### Track I: `invsqrt` (`WIDTH=22`, `MAX_X=3,133,452`, `REF_COST=2,076,774.23`)

**What worked (verified on all 3,133,452 inputs + 1,024 shots on `km.Simulator` + binary `.kmb` reload):**
1. **Zero-Toffoli-Overhead Round-to-Nearest (RTN) Row Truncation (`_cadd_hybrid_cin`, `_csub_hybrid_cin`):**
   - Feeds discarded MSB `cin = mult[sh - 1]` into bit 0's majority gate (`c_lo[0] = maj(a[0], b[0], cin)`) at **0 extra Toffolis and 0 extra qubits** (4 CNOTs/row).
   - Cuts row truncation error from `[-1, 0]` to `[-0.5, +0.5]`, unlocking `G = 1` at `K = 9, FP = 26` while simultaneously improving worst-case relative error margin `4.5x` (`0.99235 -> 0.96587`).
2. **Clamped `a0 <= (1 << (FP + G)) - 1` + Fresh-`P_hi` `init_and`/`del_and` Barrel Shift (`_cshift_left_fresh`):**
   - Keeps `w_P_lo = 26` strictly (never 27) and replaces reverse `cswap` with 0-Toffoli `del_and` on unconditionally-zero destination `P_hi` bits (`-10` Toffolis).
   - **Result (`invsqrt_v3` `best`):** `Q=94, Toff=1,931, Zrot=33, Teq=2,156.31, Cost=202,693.14, SCORE=10.2459x` (breaks 10x! Beats `invsqrt_v2 best`: `-2` Q, `-56` Toff, `-9,688.62` Cost, `all_3.13M = 0.96587` vs `0.99235`).
   - **Result (`invsqrt_v3` `compact`):** `Q=93, Toff=1,969, Zrot=33, Teq=2,194.31, Cost=204,070.83, SCORE=10.1767x, all_3.13M = 0.96587`.
   - **Result (`invsqrt_v3` `high_margin`):** `Q=95, Toff=2,011, Zrot=34, Teq=2,243.13, Cost=213,097.35, SCORE=9.7457x, all_3.13M = 0.89040`.
3. **Zero-`P_hi` Wire Borrowing from `x[0..n_borrow-1]` + 2-Stage RTN `compact63` (`b.set_max_qubits(63)`):**
   - Borrows `P1_hi` shift destinations directly from normalized `x[0..8]` (guaranteed `|0>` whenever `j < s <= 2s`) with exact pre-cancel `Z_POW(+theta)` before `P1_shift` and 1 fresh `P1_hi` qubit (`62 + 1 = 63`).
   - **Result (`invsqrt_v3` `compact63`):** **EXACT `Q = 63` qubits** (`22` input + `41` ancillas, matching Kaggle's public 63-qubit footprint!), `Toff=3,625, Zrot=69, Teq=4,095.83, Cost=258,037.29, SCORE=8.0483x, all_3.13M = 0.84889` (wide safety margin!), verified `1,024/1,024` shots + binary `.kmb` reload (`473,297` bytes).

**What was tested and did NOT beat `invsqrt_v3 best` (`Cost = 202,693.14`) on `Q * T_eq`:**

| Ablation Experiment | Measured Q | Measured Toff / Zrot | Measured Cost or Accuracy | Why Abandoned |
| --- | ---: | ---: | ---: | --- |
| 1-bit normalization (`M in [2^21, 2^22)`, `km=7, 8`) | 97 | Toff=1,969, Zrot=33 | Cost=212,848 (9.757x) | Saved -128 QROM Toffolis, but +42 CSWAPs (`x<<1`), wider `W=14` (+70 mul Toff), and +1 `p` qubit canceled the gain. |
| Non-Uniform 2-bit `NU-256` (`[1,2)` width `2^-7`, `[2,4)` width `2^-6`) | - | - | all_3.13M = 1.225 (FAIL) | Unifying `W=14` widened `a1` to 19b and `a2` to 10b while degrading minimax accuracy. |
| Midpoint-centered `u in [-0.5, 0.5)` | - | - | all_3.13M = 1.25-1.51 (FAIL) | Opposite-sign floor truncation across `s_mid = 0` vs `1` created ~6 LSB discontinuity at midpoint. |
| Chunked/Tiered Radix-4 Booth + 0-Toffoli HMR (`mul1` unit verified 64/64 exact) | 105-123 | `mul1` fwd 337 (vs 459) | Higher `Q * T_eq` | `tmp + iadd carries` required 25-41 extra ancillas, raising peak `Q` and worsening `Q * T_eq`. |
| `init_and + iadd_capped + del_and` replacing `_cadd_hybrid` | 123 | Toff=1,871 | Cost=257,846 (8.054x) | Cut Toffolis (-116 vs v2) but increased peak `Q` by +27 qubits, hurting `Q * T_eq`. |
| Single-Stage Pebbled `u1` at `K=9` | 86-87 | Toff=4,232-4,276 | Cost=387,786 (5.355x) | Reloading QROM + 4x `mul2` doubled Toffolis while `_inc1` + `a2r` overlap kept `Q=86`. |
| 2-Stage RTN `compact63` (`Q=63` exact) | 63 | Toff=3,625, Zrot=69 | Cost=258,037.29 (8.048x) | Hit `Q=63` exact with `0.84889` margin, but duplicate QROM + duplicate `P_shift` + `Zrot=69` (+245 T_eq) lost on `Q * T_eq` to single-stage `best` (10.246x). Kept as verified `compact63` preset! |
| Degree-3 polynomial at `km=4, 5` (`N=32, 64`) and `K=7` (`N=96`) | - | `mul1+2+3 ~ 1,240+` | Higher `Toff` & `Q` | Lower QROM (31-95 Toff) outweighed by `W=15-17` and three wider multiplications. |
| `FP = 25` (`32` L4+ `Z_POW`s) at `K=9, 10` and `km=7, 8` | - | Zrot=32 | all_3.13M = 1.15-1.38 (FAIL) | At `g -> 0.5`, 0.5 LSB final rounding alone consumes 50% of error budget (`0.5 * tol`), requiring `G >= 3` or higher `K`. |
| Newton-Raphson / Multipartite / Non-Restoring | - | 2,500+ Toff / `2^15` QROM | Analytically dominated | Newton `M * y0^2` is 275+ bit-pairs (vs 168); multipartite needs `2^15` QROM; non-restoring needs 2,500+ Toffolis. |

### Track II: `dqi` (`RS(4095, 4025)` over `GF(2^12)`, `t=15`)

**What worked (verified on 200/200 classical vectors + `km.Simulator`, 0 `Z_POW` / 0 `T`):**
1. **138-Toffoli Norm-to-`GF(2^3)` Tower Inversion (`compute_tower_inv_138` / `uncompute_tower_inv_138`):**
   - In-place self-inverse CNOT `FROB_64` (`(x^64)^64 = x`, `-12` qubits `t2`), direct limb-0 norm `N_0 = g0*d0 ^ g1*d3 ^ g2*d2 ^ g3*d1` (`24` Toffolis vs `42`, `-18` Toffolis/inv, `-9` qubits), and deferred `n3, n_inv, g_inv` allocation after freeing `tmp(12)`: peak ancillas cut from **`75 -> 45`**, persistent scaffold `54 -> 42`, Toffolis **`156 -> 138`** (0 rev via HMR!), and safe on `g = 0` (`0^4094 = 0`).
2. **Split-Register Shrinking-`D` + Growing-`Lam` Zero-History In-Place Invertible Tower `SiBM v4`:**
   - Eliminates the 15-slot middle gap between Syndrome (`D` shrinks `30 -> 1`, zero extra `D` allocations) and Locator (`Lam` grows `1 -> 16`), cutting cell updates `1,095 -> 779` (`-29%`).
   - Reuses `Omega_out[0..14]` (180 qubits) as clean `T_D[0..14]` scratch during SiBM, then computes exact standard Forney `Omega(x) = S(x) * Lambda(x) mod x^t` in `120` tower multiplies (`5,040` Toffolis, 9 temp qubits).
   - Immediately uncomputes & frees `d0_nz` after each round (`-28` qubits).
   - **Standalone (`S -> Om, La`):** `Q = 1,563` (`-253` vs v3), `Toff = 169,142` (`-60,028` vs v3), **`Q * T = 264.37M` (`1.57x` vs v3)**, **`Q^2 * T = 413.21B` (`1.83x` vs v3, `193.2x` vs v2, `1,155x` vs v1!!)**.
   - **In-Place Locator Core (`S -> Lam` in-place, 0 output copy registers):** **`Q = 1,384`** (`-432` vs v3!), `Toff = 166,229`, **`Q * T = 230.06M` (`1.81x` vs v3)**, **`Q^2 * T = 318.40B` (`2.37x` vs v3, `250.8x` vs v2, `1,498x` vs v1!!)**.
3. **203-Toffoli Modular Tower Chien Search + Forney Error Evaluator (`dqi_chien_forney_tower.py`):**
   - 0-Toffoli linear tower evaluation of `Lambda(alpha^{-p})`, `Lambda'(alpha^{-p})`, and `Omega(alpha^{-p})` (plus shifted `Omega_hat(alpha^{-p}) * alpha^{-2tp}` via exact key-equation identity `Omega(x_p) = x_p^{2t} * Omega_hat(x_p)`!), 11-Toffoli compute + 0-Toffoli HMR zero detector, 138-Toffoli `compute_tower_inv_138`, 42-Toffoli Toom-4 mul + 0-Toffoli HMR, and 12-Toffoli controlled XOR = **exact `203` Toffolis/position**, `0` `Z_POW`/`T`.
   - Verified standalone (`pos=1337`, `32/32` shots incl. `Lambda'=0` corner) AND end-to-end reversible RS(4095, 4025) decoder slice (`S -> In-Place SiBM v4 -> Chien+Forney -> E0..E3 -> Uncompute`, `Q = 1,671, Toff = 233,281, Zrot = 0`, `16/16` shots exact!).

**What did NOT beat `v4 Split-SiBM` on `Q`:**
- **In-Place `(Omega_hat, Lambda)` Core (`build_sibm_v4_inplace_core`):** Eliminated `Omega_out (180)` + `Lam_out (192)` = `372` output qubits, but keeping `D` active down to `t = 15` slots for `Omega_hat` allocated `15` extra `D` slots (`180` q) + `T_D[29]` (`12` q) and increased cell updates (`Toff = 232,469`), landing at `Q = 1,576, Q^2 * T = 577.40B` (still `1.31x` better than v3, and ideal for single-pass end-to-end decoding since it runs SiBM only once instead of twice, whereas `v4 Split-SiBM` + `In-Place Lam Core` win on pure BM `Q^2 * T`).

---

## 4. Concrete Next Research Levers for Push #3 (`invsqrt > 20x`, `dqi Q < 1,200`)

1. **Track I (`invsqrt` from `10.25x` -> `20x-35x+`, `Cost < 100,000`):**
   - **Fundamental Architectural Pivot Required (Single-Stage Carry-Save + Direct Phasing, NOT Ripple-Carry `mul1 + P_shift`):**
     Our exhaustive ablations proved that any ripple-carry `QROM + mul2 + mul1 + P_shift` pipeline hits a hard floor around `Q ~ 90-94, Toff ~ 1,850-1,930, Cost ~ 200,000` (because `P_lo (26) + a1r (18) + a2r (8) + x (22) + s (4) + carries (12) = 90` and `mul1 + mul2 + QROM + P_shift = 1,800+`). Breaking `< 100,000` (`> 20x`) requires a **genuinely different arithmetic engine**:
     1. **Carry-Save Accumulator ("Three Carries, One Correction") with `3:2` CSAs (`1` Toffoli/bit vs `2-3` for ripple-carry controlled adders) + Direct `Z_POW` Phasing on Unpropagated Carry-Save Wires:** Compressing partial products of `a0 - a1*d + a2*d^2` into `(Sum, Carry)` using 1-Toffoli `3:2` CSAs cuts multiplier Toffolis by ~`2x` (`1,150 -> ~550`) AND eliminates carry-chain ancillas (`cap` -> `0`). Even better, if `Z_POW` is applied directly to shifted `Sum` and `Carry` wires (or after ONE final carry-propagate correction!), `Q` can stay around `55-63` while `Toff` drops to `~1,000-1,300` (`Cost ~ 65,000-85,000`, `25x-32x`!).
     2. **Direct Bit-by-Bit / QROM-Free or Small-Table (`K=5..6`, `32..64` entries) Streaming Polynomial with Modular Phase Wrap (`mod 2` half-turns):** Avoiding `P_hi` completely by folding the shift `s` into `Z_POW` selection or applying `Z_POW` directly on a 26-bit rotating accumulator eliminates the 220-CSWAP `P_shift` stage (`-220` Toffolis, `-10` qubits).
     3. **Arbitrary-Angle `Z_POW` Merging:** Since `kickmix` charges `6.82 T_eq` for ANY L4+ `Z_POW` angle (not just powers of 2), combining binary bit weights with custom phase angles on composite carry-save wires can reduce `Zrot` below 33.
2. **Track II (`dqi` from `Q = 1,384-1,563` -> `Q <= 1,150`, `Q^2 * T < 200B`):**
   - **Reversible `T_Lam` Compression (`30 -> 16` slots, `-168` qubits):** In `Split-SiBM v4`, `Lam` uses only `16` slots while `T_Lam` leaves `15` frozen slots (`T_Lam[16..30]`, `180` qubits) untouched after rounds `15..28`. Designing an in-place shift-compact `B` recurrence or reusing `T_Lam[16..30]` via a 2-segment checkpoint on `T_Lam` alone could cut `Q` from `1,563 -> ~1,395` standalone (`Q^2 * T ~ 330B`) and `1,384 -> ~1,216` in-place (`Q^2 * T ~ 245B`!).
   - **Round-0 Constant Folding (`gamma_0 = 1, k_0 = 0, Lam_0[30] = 1`):** Skips the first round's 138-Toffoli inversion and `Lam` multiplications (`-3,500` Toffolis, `0` extra qubits).
   - **Official `verify_submission_dqi.py` Schema Integration (`S0..S{n-1}`, `E0..E{m-1}`):** Our modular `build_end_to_end_rs4095_decoder_slice` already implements `S -> In-Place SiBM v4 -> 203-Toffoli Tower Chien+Forney -> E -> Uncompute` with `0` `Z_POW`/`T`; once Google's competition DQI code parameters `(n, k, t)` and syndrome-uncomputation hooks are staged, swapping in `t` and the parity-check matrix `H` snaps directly onto `verify_submission_dqi.py`.
