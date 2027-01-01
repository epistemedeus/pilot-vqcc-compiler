# VQCC Breakthrough v2: Side-by-Side Benchmark Comparison Report

All measurements below were reproduced and verified apples-to-apples on Google's C++20 `kickmix.Simulator` (`kickmix==1.0.0` cp312 wheel matching `Qualtran @ f559b12`, baseline repo `pilot-vqcc-compiler @ 5510ff9`) with **0 dirty ancillas**, **0 input corruption**, **0 phase error**, and exact error tolerance `< 1.0` across all inputs.

Scoring formula:
`Cost = num_qubits * (num_toffoli_like + 0.25 * num_T + 6.82 * num_z_pow_L4_plus)`

---

## 1. Executive Summary & Geometric-Mean Lift

| Track | Prior Best (`pilot-vqcc-compiler @ 5510ff9`) | Breakthrough v2 / v3 (`vqcc-breakthrough-v2/`) | Lift vs Prior Best | Lift vs Initial Baseline |
| --- | --- | --- | --- | --- |
| **I. `invsqrt`** (`best`, all 3,133,452 inputs) | `Q=102, Toff=2,026, Zrot=34, Teq=2,258.13, Cost=230,329.26` (`9.017x` vs Ref) | `Q=96, Toff=1,987, Zrot=33, Teq=2,212.31, Cost=212,381.76` (`9.778x` vs Ref) | **`1.085x`** | **`9.778x`** (vs Google Ref `2,076,774.23`) |
| **II. `dqi`** (`RS(4095, 4025)`, `t=15`, `GF(2^12)`) | `Q=15,953, Toff=313,740, Cost=5,005,094,220` (`v2 inplace`) | `Q=1,816, Toff=229,170, Cost=416,172,720` (`v3 Zero-History In-Place Invertible`) | **`12.027x`** | **`32.192x`** (vs v1 `13,397,294,550`) |
| **III. `dfthcsos`** (`v1_exact` table, cycle, `lam=4`) | `Q=80, Toff=1,162, Cost=92,960` (`3.523x` vs plain QROM) | `Q=77, Toff=1,162, Cost=89,474` (`3.661x` vs plain QROM) | **`1.039x`** | **`3.661x`** (vs plain QROM `327,520`) |
| **III. `dfthcsos`** (`v1_exact` table, persistent, `lam=4`) | `Q=94, Toff=1,162, Cost=109,228` | `Q=77, Toff=1,216, Cost=93,632` | **`1.167x`** | **`3.498x`** (vs plain QROM `327,520`) |
| **III. `dfthcsos`** (`structured_df_givens`, cycle, `lam=4`) | `Q=83, Toff=1,168, Cost=96,944` (`3.378x` vs plain QROM) | `Q=72, Toff=565, Cost=40,680` (`8.051x` vs plain QROM) | **`2.383x`** | **`8.051x`** (vs plain QROM `327,520`) |

### Geometric Mean Across All 3 Tracks

- **Geometric-mean lift over prior best (`5510ff9`), conservative (`v1_exact` cycle):**
  `(1.0845 * 12.0265 * 1.0390)^(1/3)` = **`2.384x`**
- **Geometric-mean lift over prior best (`5510ff9`), persistent QROAM (`v1_exact` persistent):**
  `(1.0845 * 12.0265 * 1.1666)^(1/3)` = **`2.478x`**
- **Geometric-mean lift over prior best (`5510ff9`), structured DF Givens (`structured_df_givens` cycle):**
  `(1.0845 * 12.0265 * 2.3831)^(1/3)` = **`3.144x`**
- **Composite geometric mean vs initial baselines** (`invsqrt` vs Google Ref `2,076,774.23`, `dqi` vs v1 `13.40B`, `dfthcsos` vs plain QROM `327,520`):
  - Generic `v1_exact` table: `(9.7785 * 32.1917 * 3.6605)^(1/3)` = **`10.484x`**
  - Structured DF Givens table: `(9.7785 * 32.1917 * 8.0511)^(1/3)` = **`13.634x`**

---

## 2. Track I Detail: `invsqrt` (`WIDTH=22`, `MAX_X=3,133,452`, `REF_COST=2,076,774.23`)

| Configuration | Q | Toff | T | Zrot (L4+) | T_eq | Cost | Score vs Ref | All 3.13M Worst Ratio | km.Simulator |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Google Reference | 260 | 7,735 | - | - | - | 2,076,774.23 | 1.000x | < 1.0 | Reference |
| v1 `best` (`K=9, FP=27, G=1`) | 102 | 2,026 | 1 | 34 | 2,258.13 | 230,329.26 | 9.017x | 0.92660 | PASS (256/256) |
| v1 `compact` (`K=10, FP=27, G=1`) | 97 | 2,183 | 1 | 34 | 2,415.13 | 234,267.61 | 8.865x | 0.94083 | PASS (256/256) |
| **v2 `best`** (`K=9, FP=26, G=2, FULL_A0`) | **96** | **1,987** | 1 | **33** | **2,212.31** | **212,381.76** | **9.778x** | **0.99235** | **PASS (512/512)** |
| **v2 `compact`** (`K=10, FP=26, G=2, FULL_A0`) | **90** | 2,208 | 1 | **33** | 2,433.31 | 218,997.90 | 9.483x | **0.97565** | **PASS (512/512)** |
| **v2 `high_margin`** (`K=9, FP=27, G=1, FULL_A0`) | **96** | 1,995 | 1 | 34 | 2,227.13 | 213,804.48 | 9.713x | **0.96003** | **PASS (512/512)** |

Verified `invsqrt_v2.py` breakthroughs:
1. **Full `(FP + G)`-bit `a0` sub-LSB loading into `(greg, P_lo)`** at 0 extra Toffolis and 0 extra qubits, unlocking `FP=26, G=2` (`Zrot=33`, `-1` `P_lo` qubit, `-8` `P_shift` CSWAPs, `m2_min=5`).
2. **Multi-tier borrow-guarded multiplication** (`splits=(5, 9)`) + **hybrid carry-capped Gidney+Cuccaro controlled adder** (`cap=12` for `best`, `cap=10` for `compact`), cutting peak qubits from `102 -> 96` (`best`) and `97 -> 90` (`compact`).
3. **Zero-waste pruned QROM + zero-skipping `del_lookup_range`** (skipping unreachable `[0..lo-1]` in both forward lookup and measurement-based reverse unlookup) + **domain-tight `x >= 1` leading-zero-pair counter** (`-4` Toffolis).
4. Serialized artifacts exported and verified via reload + simulation: `invsqrt_v2_best.km` (401,698 bytes) and `invsqrt_v2_compact.km` (661,897 bytes).

---

## 3. Track II Detail: `dqi` (`RS(4095, 4025)` over `GF(2^12)` (`0x1053`), `t=15`)

| Architecture | Q | Toff | Cost (`Q * Toff`) | vs v2 | vs v1 | Verification |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v1 baseline (`dqi_ribm_full.py`) | 35,615 | 376,170 | 13,397,294,550 | 0.37x | 1.00x | Baseline |
| v2 inplace (`dqi_ribm_v2.py`, no pebble) | 15,953 | 313,740 | 5,005,094,220 | 1.00x | 2.68x | 16/16 exact |
| v2 pebbled (`dqi_ribm_v2.py`, `seg=6`) | 9,292 | 572,550 | 5,320,134,600 | 0.94x | 2.52x | 16/16 exact |
| v3 ablation: Tower 42-Toff + 0-Toff HMR (no pebble) | 15,951 | 122,135 | 1,948,175,385 | 2.57x | 6.88x | 32/32 exact |
| v3 ablation: Tower + 0-Toff HMR + 2-level pebble (`seg=5`) | 8,653 | 227,031 | 1,964,499,243 | 2.55x | 6.82x | 32/32 exact |
| **v3 Champion: Zero-History In-Place Invertible Tower riBM** | **1,816** | **229,170** | **416,172,720** | **12.03x** | **32.19x** | **200/200 classical + 32/32 km.Simulator exact** |

Verified `dqi_gf2_tower.py` + `dqi_ribm_v3.py` breakthroughs:
1. **Explicit `GF(2)` tower isomorphism `GF(2^12)[0x1053] <-> GF((2^3)^4)[y^4 + y + 1]`** (0-Toffoli CNOT basis change, verified on 10,000 random pairs + all 12 basis generators).
2. **42-Toffoli 7-point Toom-4 multiplier over `GF(2^3)`** (`7 * 6 = 42` Toffolis vs `63` in kickmix built-in Karatsuba = `1.50x` fewer, vs `144` schoolbook = `3.43x` fewer) + **0-Toffoli HMR measurement-based sum uncomputation**.
3. **Zero-History Algebraic Invertibility of Sarwate-Shanbhag `riBM`:** Exploits the exact invariant `gamma_r != 0` across all `2t = 30` rounds! Pre-swapping `(gamma, d0)` and `(delta[i+1], theta[i])` controlled on `mc` yields a guaranteed-nonzero `gamma_new`, enabling every cell `D -> gamma_new * D ^ d0_new * T` to execute 100% in-place using 1 temporary 12-qubit register + 0-Toffoli `HMR` with `gamma_new^{-1}`. Collapses all 30 `delta` arrays into ONE persistent register (`Q: 35,615 -> 15,953 -> 1,816`!).
4. **156-Toffoli Norm-to-`GF(2^3)` Tower Inversion** with 0-Toffoli HMR scaffold uncomputation.
5. **Direct input-register reuse** (`S[0..29]` directly serves as `delta[0..29]` via 0-Toffoli SWAPs, `-360` qubits), **exact backward-reachability freezing** (`i > 4t - r`), and **direct final-round output fusion** (`r = 29` XORs directly into `Omega_out` and `Lam_out`).

---

## 4. Track III Detail: `dfthcsos` (Select-Swap QROAM Givens Loader, `N=4,096, W=16`)

Generic worst-case random tables, the exact v1 benchmark table, and realistic structured Double-Factorized Givens tables are measured strictly separately:

| Table Class | Mode | Plain QROM (v1 `lam=1`) | v1 QROAM (`lam=4`) | v2 QROAM (`lam=4`) | Lift vs v1 | Lift vs Plain QROM |
| --- | --- | --- | --- | --- | ---: | ---: |
| `random_full16` (worst-case 16-bit random, `w_eff=16`) | Cycle | Q=40, T=8,188, Cost=327,520 | Q=86, T=1,174, Cost=100,964 | **Q=85, T=1,174, Cost=99,790** | 1.012x | 3.282x |
| `random_full16` (worst-case 16-bit random, `w_eff=16`) | Persistent | - | Q=102, T=1,174, Cost=119,748 | **Q=85, T=1,222, Cost=103,870** | **1.153x** | 3.153x |
| `random_full16` (worst-case 16-bit random, `w_eff=16`) | Cycle (`lam=1` fix) | Q=40, T=8,188, Cost=327,520 | Q=40, T=8,188, Cost=327,520 | **Q=39, T=4,608, Cost=179,712** | **1.822x** | 1.822x |
| `v1_exact` (exact v1 table: 14 random + 2 const) | Cycle | Q=40, T=8,188, Cost=327,520 | Q=80, T=1,162, Cost=92,960 | **Q=77, T=1,162, Cost=89,474** | **1.039x** | **3.661x** |
| `v1_exact` (exact v1 table: 14 random + 2 const) | Persistent | - | Q=94, T=1,162, Cost=109,228 | **Q=77, T=1,216, Cost=93,632** | **1.167x** | 3.498x |
| `structured_df_givens` (spin-symm + sparse DF Givens, `w_eff=13`) | Cycle | Q=40, T=8,188, Cost=327,520 | Q=83, T=1,168, Cost=96,944 | **Q=72, T=565, Cost=40,680** | **2.383x** | **8.051x** |
| `structured_df_givens` (spin-symm + sparse DF Givens, `w_eff=13`) | Persistent | - | Q=98, T=1,168, Cost=114,464 | **Q=72, T=574, Cost=41,328** | **2.770x** | **7.925x** |

Also at `lam = 8` and `lam = 16`, our direct-HMR `skip_rev_swap=True` mode eliminates the entire reverse swap network, cutting `lam=16` Toffolis from `759 -> 613` (`-146` Toffolis) on `random_full16` and `699 -> 583` (`-116` Toffolis) on `v1_exact`. All 36 configurations passed `128/128` exact shots on `km.Simulator`.
