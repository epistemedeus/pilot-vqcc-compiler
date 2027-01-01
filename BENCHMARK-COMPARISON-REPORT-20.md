# VQCC Enter-to-Win Push #2 (Wave 20): Benchmark Comparison Report

All measurements below were executed and verified apples-to-apples on Google's C++20 `kickmix.Simulator` (`kickmix==1.0.0`, reporting `km.__version__='0.1'`) with **0 dirty ancillas**, **0 input corruption**, **0 phase error**, strict official register schemas, and exact accuracy checks.

Scoring formulas:
- **Track I (`invsqrt`):** `Cost = Q * (Toff + 0.25 * T + 6.82 * Zrot_L4_plus)`, compared against Google Reference `REF_COST = 2,076,774.23` across all `3,133,452` inputs `x in [1, 3,133,452]` (`|((ph_turn - 1/sqrt(x) + 0.5) % 1.0) - 0.5| < 2^-24 / sqrt(x)`).
- **Track II (`dqi`):** BOTH linear `Q * T` AND Kaggle's official quadratic **`Q^2 * T`** (`R(eps+) * Q^2 * T`, with strictly `0` `Z_POW` and `0` `T` gates).

---

## 1. Executive Summary (Build #19 -> Push #2 / Wave 20)

| Track | Build #19 Prior Best (`pilot-vqcc-compiler`) | Push #2 / Wave 20 (`vqcc-push2-v3/`) | Lift vs Build #19 | Lift vs Initial Baseline |
| --- | --- | --- | ---: | ---: |
| **I. `invsqrt` (`best`, all 3.13M)** | `Q=96, Toff=1,987, Zrot=33, Cost=212,381.76` (`9.7785x`) | **`Q=94, Toff=1,931, Zrot=33, Cost=202,693.14` (`10.2459x`)** | **`1.0478x`** | **`10.2459x`** vs Google Ref (`2,076,774.23`) |
| **I. `invsqrt` (`compact63`, `Q=63` exact)** | `Q=90, Toff=2,208, Cost=218,997.90` (`v2 compact`) | **`Q=63, Toff=3,625, Zrot=69, Cost=258,037.29` (`8.0483x`, `all3M=0.84889`)** | `-27` Q (`Q=63` exact!) | **`8.0483x`** vs Google Ref |
| **II. `dqi` Standalone (`S -> Om, La`, `Q*T`)** | `Q=1,816, Toff=229,170, Q*T=416,172,720` (`v3`) | **`Q=1,563, Toff=169,142, Zrot=0, Q*T=264,368,946`** (`v4 Split-SiBM`) | **`1.5742x`** | **`50.68x`** vs v1 (`18.93x` vs v2) |
| **II. `dqi` Standalone (`S -> Om, La`, official `Q^2*T`)** | `Q^2*T = 755,769,659,520` (`v3`) | **`Q^2*T = 413,208,662,598`** (`v4 Split-SiBM`) | **`1.8290x`** | **`1,154.7x`** vs v1 (`193.2x` vs v2) |
| **II. `dqi` In-Place Lam Core (0 copies, official `Q^2*T`)** | `Q=1,816, Q^2*T=755,769,659,520` (`v3`) | **`Q=1,384, Toff=166,229, Zrot=0, Q^2*T=318,404,335,424`** | **`2.3736x`** | **`1,498.5x`** vs v1 (`250.8x` vs v2) |
| **II. `dqi` Modular Tower Chien+Forney** | Not yet built in Build #19 | **203 Toff/pos (`Zrot=0`), End-to-End 4-pos slice `Q=1,671, Toff=233,281`** | New capability | `200/200` classical + `16/16` E2E `km.Simulator` |

---

## 2. Track I Detail: `invsqrt_v3.py` & Official Binary `.kmb` Exports

| Configuration | Q | Toff | T | Zrot (L4+) | T_eq | Cost | Score vs Ref | All 3,133,452 Worst Ratio | Worst `x` | `km.Simulator` (1,024 shots) | Binary `.kmb` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Google Reference | 260 | 7,735 | - | - | - | 2,076,774.23 | 1.0000x | < 1.0 | - | Reference | - |
| v1 `best` (`K=9, FP=27, G=1`) | 102 | 2,026 | 1 | 34 | 2,258.13 | 230,329.26 | 9.0165x | 0.92660 | - | PASS (256/256) | - |
| v2 `best` (`K=9, FP=26, G=2`) | 96 | 1,987 | 1 | 33 | 2,212.31 | 212,381.76 | 9.7785x | 0.99235 | 1,056,765 | PASS (512/512) | `.km` only |
| **v3 `best` (`K=9, FP=26, G=1, RTN`)** | **94** | **1,931** | **1** | **33** | **2,156.31** | **202,693.14** | **10.2459x** | **0.96587** | **1,056,319** | **PASS (1,024/1,024)** | **`invsqrt_v3_best.kmb` (230,267 B)** |
| **v3 `compact` (`cap=10, RTN`)** | **93** | **1,969** | **1** | **33** | **2,194.31** | **204,070.83** | **10.1767x** | **0.96587** | **1,056,319** | **PASS (1,024/1,024)** | - |
| **v3 `high_margin` (`FP=27, G=1, RTN`)** | **95** | **2,011** | **1** | **34** | **2,243.13** | **213,097.35** | **9.7457x** | **0.89040** | **1,062,496** | **PASS (1,024/1,024)** | - |
| **v3 `compact63` (`Q=63` exact, 2-stage RTN)** | **63** | **3,625** | **1** | **69** | **4,095.83** | **258,037.29** | **8.0483x** | **0.84889** | **2,981,837** | **PASS (1,024/1,024)** | **`invsqrt_v3_compact63.kmb` (473,297 B)** |

### Weakest-Case & Official `.kmb` Schema Analysis (`invsqrt_v3`)
- **Official `.kmb` Schema Compliance:** Both `invsqrt_v3_best.kmb` (230,267 bytes) and `invsqrt_v3_compact63.kmb` (473,297 bytes) were exported via `c.to_file(path, format="kmb")`, verified to begin with binary magic header `b"\xd7P\xc7\xd5"`, reloaded via `km.Circuit.from_file(path, format="kmb")`, asserted equal to the in-memory circuit (`c_reloaded == c`), asserted `list(c_reloaded.register_data.keys()) == ["x"]` with `22` distinct qubits, and simulated for `1,024/1,024` shots on `km.Simulator` with `0` dirty ancillas and `0` input corruption.
- **Worst-Case Margin Analysis:** Build #19's `invsqrt_v2 best` had worst-case relative error `0.99235` at `x = 1,056,765` (only `0.765%` margin below the `1.0` failure cliff). Our Zero-Toffoli-Overhead RTN truncation (`invsqrt_v3 best`) simultaneously broke `10x` (`10.2459x`, `-9,688.62` Cost) AND expanded worst-case headroom by **4.46x** (`0.96587` at `x = 1,056,319`, `3.413%` safety margin across all `3,133,452` inputs!). Our `compact63` preset reaches **exact `Q = 63`** (`22` input + `41` ancillas) with an even wider `15.11%` safety margin (`0.84889` at `x = 2,981,837`).

---

## 3. Track II Detail: `dqi_ribm_v4.py` & `dqi_chien_forney_tower.py` (`RS(4095, 4025)`, `t=15`)

All `dqi` v4 circuits contain **EXACTLY `0` `Z_POW` gates and `0` `T` gates** (pure Toffoli/Clifford + HMR).

| Architecture / Module | Q | Toff | Zrot/T | Linear `Q * T` | Official `Q^2 * T` | vs v3 (`Q*T` / `Q^2*T`) | vs v2 (`Q*T` / `Q^2*T`) | Verification |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| v1 baseline (`dqi_ribm_full.py`) | 35,615 | 376,170 | 0 | 13,397,294,550 | 477,144,645,398,250 | 0.03x / 0.002x | 0.37x / 0.17x | Baseline |
| v2 inplace (`dqi_ribm_v2.py`) | 15,953 | 313,740 | 0 | 5,005,094,220 | 79,846,268,091,660 | 0.08x / 0.009x | 1.00x / 1.00x | 16/16 exact |
| v3 Zero-History riBM (`dqi_ribm_v3.py`) | 1,816 | 229,170 | 0 | 416,172,720 | 755,769,659,520 | 1.00x / 1.00x | 12.03x / 105.65x | 32/32 exact |
| **v4 Split-SiBM (`S -> Om, La`)** | **1,563** | **169,142** | **0** | **264,368,946** | **413,208,662,598** | **1.57x / 1.83x** | **18.93x / 193.23x** | **200/200 classical + 32/32 exact** |
| **v4 Split-SiBM (`S -> La only`)** | **1,563** | **164,102** | **0** | **256,491,426** | **400,896,098,838** | **1.62x / 1.89x** | **19.51x / 199.17x** | **32/32 exact** |
| **v4 In-Place Lam Core (0 copies)** | **1,384** | **166,229** | **0** | **230,060,936** | **318,404,335,424** | **1.81x / 2.37x** | **21.76x / 250.77x** | **32/32 exact** |
| **v4 In-Place `(Om_hat, Lam)` Core** | **1,576** | **232,469** | **0** | **366,371,144** | **577,400,922,944** | **1.14x / 1.31x** | **13.66x / 138.29x** | **32/32 exact** |
| **Tower Chien+Forney (1 pos, `pos=1337`)** | **494** (`110` anc) | **203** | **0** | 100,282 | 49,539,308 | New module | New module | **200/200 classical + 32/32 (incl. `Lam'=0`)** |
| **End-to-End RS(4095,4025) 4-pos Slice** | **1,671** | **233,281** | **0** | 389,812,551 | 651,376,772,721 | Full E2E (`S -> E0..E3`) | Full E2E | **16/16 exact (0 dirty ancillas)** |

### Key Verified Track II Engineering Gains
1. **138-Toffoli Norm-to-`GF(2^3)` Tower Inversion (`compute_tower_inv_138`):** Cut inversion Toffolis from `156 -> 138` (`0` reverse Toffolis via HMR!) and peak ancillas from `75 -> 45` (`42` persistent scaffold), verified `64/64` shots including `g = 0` (`0^4094 = 0`).
2. **Split-Register Shrinking-`D` + Growing-`Lam` + `Omega_out` Reuse:** Cut standalone `S -> (Om, La)` qubits by **`-253`** (`1,816 -> 1,563`) and Toffolis by **`-60,028`** (`229,170 -> 169,142`), achieving **`1.83x` lower official `Q^2 * T`** vs Build #19 v3 (`193.2x` vs v2, `1,154.7x` vs v1!).
3. **In-Place Locator Core (`Q = 1,384`):** Eliminating output copy registers cut qubits by **`-432`** vs v3 (`1,816 -> 1,384`), slashing official `Q^2 * T` by **`2.37x`** vs v3 (`250.8x` vs v2, `1,498.5x` vs v1!).
4. **End-to-End Modular Tower Chien + Forney:** Exploited the exact key-equation identity `Omega(x_p) = x_p^{2t} * Omega_hat(x_p)` at every root of `Lambda` to wire 0-Toffoli linear Chien/Forney directly onto `build_sibm_v4_inplace_core` at **exact `203` Toffolis/position** (`0` `Z_POW`/`T`), passing `16/16` end-to-end shots on `km.Simulator` (`S0..S29` restored untouched, exact `E0..E3` recovered).
