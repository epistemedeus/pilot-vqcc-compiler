"""pilot-vqcc-compiler: 9.017x Verifiable Quantum Circuit Compiler for Google Quantum AI VQCC Benchmark I (invsqrt).

Key architectural breakthroughs over Google Reference (Q=260, T=7,735, cost=2,076,774) and b0_a1 (Q=166, T=3,141, 3.694x):
1. Chebyshev Minimax Degree-2 (D=2) QROM with Exact All-Delta L-infinity Polish:
   Eliminates the cubic register and entire third multiplication (forward + reverse).
2. Zero-Scratch Hybrid Controlled-Gidney Adder (`_cadd_gidney_v7`):
   Combines Craig Gidney's in-place 2-Toffoli/bit controlled adder on bits [0..na-1] with a
   1-Toffoli/bit carry-increment chain on upper bits [na..n-1] and a direct CCX top-bit,
   eliminating the 20-qubit scratch register at zero extra Toffoli cost (-20 peak qubits).
3. Tight 1-Bit Borrow-Guard Isolation (`c1`, `c2`) + Optimal Carry-Chain Incrementer (`_inc1`):
   Isolates multiplication carries to exact max-product bit widths (`bw1`, `bw2`) instead of
   full register widths, cutting carry ancillas and per-row adder width simultaneously.
4. Reachable-Only Unary-Iteration QROM + Measurement-Based `del_lookup`:
   After normalization, address x[W:] lies strictly in [2^(K-2), 2^K) (384 of 512 entries at K=9).
   Forward lookup via `unary_iteration(..., range(lo, hi))` skips all 128 unreachable entries
   (-128 Toffolis free), while uncomputation retains O(sqrt(N)) measurement-based `del_lookup`.
5. Exact Non-Cyclic Zero-Top Barrel Shifts (`_cshift_left_zero_top`):
   Uses minimal CSWAP count over only active bits for both `x` normalization and `P` denormalization.
6. Fractional Guard Bit (`G=1` at `FP=27`) + Unused LSB Trimming (`a1_drop`, `a2_drop`):
   Suppresses row-by-row truncated multiplication scatter without adding extra Z_POW rotations.

Verified Modes (all 3,133,452 inputs x in [1, 3,133,452] + C++20 km.Simulator):
- `best`    (K=9,  FP=27, G=1, d1=1, d2=4, m2=4): Q=102, Toff=2,026, Zrot=34, cost=230,329 -> 9.017x (all_x=0.9266)
- `compact` (K=10, FP=27, G=1, d1=2, d2=4, m2=5): Q=97,  Toff=2,183, Zrot=34, cost=234,268 -> 8.865x (all_x=0.9408)
"""

from __future__ import annotations

import argparse
import math
import random
from fractions import Fraction
import numpy as np
import kickmix as km

WIDTH = 22
NP = 10
MAX_X = 3_133_452
REF_COST = 2_076_774.23

PRESETS = {
    "best":    dict(K=9,  FP=27, G=1, a1_drop=1, a2_drop=4, m2_min=4, m1_min=0),
    "compact": dict(K=10, FP=27, G=1, a1_drop=2, a2_drop=4, m2_min=5, m1_min=0),
    "ultra_margin": dict(K=9, FP=27, G=1, a1_drop=0, a2_drop=3, m2_min=4, m1_min=0),
}


def _mul_t_np(deltas: np.ndarray, mult_arr: np.ndarray, W: int, G: int, drop: int, m_min: int) -> np.ndarray:
    res = np.zeros_like(deltas)
    for b in range(m_min, W):
        sh = W - G - b - drop
        if sh >= 0:
            res += ((deltas >> b) & 1) * (mult_arr >> sh)
        else:
            res += ((deltas >> b) & 1) * (mult_arr << (-sh))
    return res


def fit_minimax_tables(K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int = 0):
    """Computes L-infinity minimax integer tables (a0, a1_sh, a2_sh) with exact all-delta polish."""
    W = WIDTH - K
    lo, hi = 1 << (K - 2), 1 << K
    g = 2.0 ** (2 - K)
    nodes = 0.5 * (1.0 - np.cos((2 * np.arange(3) + 1) * np.pi / 6.0))
    all_deltas = np.arange(1 << W, dtype=np.int64)
    all_nu = all_deltas / float(1 << W)

    base_d = np.linspace(0, (1 << W) - 1, min(257, 1 << W), dtype=np.int64)
    extras = [0, (1 << W) - 1]
    for b in range(W):
        extras.extend([1 << b, ((1 << W) - 1) ^ (1 << b), (1 << b) - 1])
    sample_deltas = np.unique(np.concatenate([base_d, np.array(extras, dtype=np.int64)]))
    sample_nu = sample_deltas / float(1 << W)
    g_init = (1 << (G - 1)) if G > 0 else 0
    tol_scale = 2.0 ** -24

    def eval_cell(i: int, deltas: np.ndarray, nu_vec: np.ndarray, ia1_sh: int, ia2_sh: int):
        y_exact = (((i + nu_vec) * g) ** (-0.5)) * (2.0 ** FP)
        m2 = _mul_t_np(deltas, np.full_like(deltas, ia2_sh), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
        u1 = ia1_sh - m2
        if int(u1.min()) < 0:
            return 999.0, 0
        prod1 = _mul_t_np(deltas, u1, W, G=G, drop=a1_drop, m_min=m1_min)
        t0 = y_exact + (prod1 - g_init) / float(1 << G)
        c0_mid = int(round(0.5 * (float(t0.min()) + float(t0.max()))))
        best_r, best_a0 = 999.0, c0_mid
        for d0 in (-2, -1, 0, 1, 2):
            ca0 = c0_mid + d0
            ff = (ca0 << G) + g_init - prod1
            if int(ff.min()) < 0:
                continue
            fph = ff >> G
            r = float(np.max(np.abs(fph - y_exact) / (tol_scale * y_exact)))
            if r < best_r:
                best_r, best_a0 = r, ca0
        return best_r, best_a0

    a0s, a1s_sh, a2s_sh = [], [], []
    for i in range(lo, hi):
        y_nodes = ((i + nodes) * g) ** (-0.5)
        c2, c1, c0 = np.polyfit(nodes, y_nodes, 2)
        ia2_init = max(0, int(round(abs(c2) * (2.0 ** (FP - a2_drop)))))
        y_s = (((i + sample_nu) * g) ** (-0.5)) * (2.0 ** FP)

        best_r, best_t = 999.0, (0, 0, ia2_init)
        for da2 in (-2, -1, 0, 1, 2):
            ia2 = max(0, ia2_init + da2)
            m2_s = _mul_t_np(sample_deltas, np.full_like(sample_deltas, ia2), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
            y_adj = y_s - sample_nu * (m2_s * (1 << a1_drop))
            ia1_cur = max(0, int(round(float(y_adj[0] - y_adj[-1]) / float(1 << a1_drop))))
            lr, la1, la0 = 999.0, ia1_cur, 0
            for step in (64, 16, 4, 1):
                ctr = la1
                for da1 in range(-3 * step, 3 * step + 1, step):
                    c_a1 = max(0, ctr + da1)
                    r, a0 = eval_cell(i, sample_deltas, sample_nu, c_a1, ia2)
                    if r < lr:
                        lr, la1, la0 = r, c_a1, a0
            if lr < best_r:
                best_r, best_t = lr, (la0, la1, ia2)

        r_all, a0_all = eval_cell(i, all_deltas, all_nu, best_t[1], best_t[2])
        if r_all > 0.85:
            b_r, b_t = r_all, (a0_all, best_t[1], best_t[2])
            for da2 in (-1, 0, 1):
                ia2 = max(0, best_t[2] + da2)
                for da1 in range(-6, 7):
                    ia1 = max(0, best_t[1] + da1)
                    r, a0 = eval_cell(i, all_deltas, all_nu, ia1, ia2)
                    if r < b_r:
                        b_r, b_t = r, (a0, ia1, ia2)
            best_t = b_t
        else:
            best_t = (a0_all, best_t[1], best_t[2])
        a0s.append(best_t[0])
        a1s_sh.append(best_t[1])
        a2s_sh.append(best_t[2])
    return a0s, a1s_sh, a2s_sh


def verify_all_inputs(K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int, a0s, a1s_sh, a2s_sh):
    """Exact vectorized check across all 3,133,452 competition inputs x in [1, 3,133,452]."""
    W = WIDTH - K
    lo = 1 << (K - 2)
    X = np.arange(1, MAX_X + 1, dtype=np.int64)
    bl = np.floor(np.log2(X)).astype(np.int64) + 1
    S = (22 - bl) // 2
    M = X << (2 * S)
    I = M >> W
    DELTA = M & ((1 << W) - 1)
    idx = I - lo

    a0_arr = np.array(a0s, dtype=np.int64)[idx]
    a1_arr = np.array(a1s_sh, dtype=np.int64)[idx]
    a2_arr = np.array(a2s_sh, dtype=np.int64)[idx]

    m2 = _mul_t_np(DELTA, a2_arr, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
    u1 = a1_arr - m2
    assert int(u1.min()) >= 0, f"u1 underflow: {u1.min()}"
    g_init = (1 << (G - 1)) if G > 0 else 0
    prod1 = _mul_t_np(DELTA, u1, W, G=G, drop=a1_drop, m_min=m1_min)
    f_full = (a0_arr << G) + g_init - prod1
    assert int(f_full.min()) >= 0, f"f_full underflow: {f_full.min()}"
    f_ph = f_full >> G

    phase = (f_ph * (1 << S)) / float(1 << (FP + NP))
    exact = 1.0 / np.sqrt(X.astype(np.float64))
    abs_err = np.abs((phase - exact + 0.5) % 1.0 - 0.5)
    tol = (2.0 ** -24) * exact
    ratios = abs_err / tol
    worst_idx = int(np.argmax(ratios))
    return float(ratios[worst_idx]), int(X[worst_idx]), int(m2.max()), int(prod1.max())


def _xor_leading_zero_pairs(builder: km.CircuitBuilder, x: km.array, s: km.array) -> None:
    z = builder.alloc_qubits(11)
    t = builder.alloc_qubits(11)
    for k in range(11):
        pair = x[2 * k:2 * k + 2]
        builder.x(pair)
        builder.init_and(pair[0], pair[1], z[k])
        builder.x(pair)
    builder.cx(z[10], t[1])
    for k in range(2, 11):
        builder.init_and(t[k - 1], z[11 - k], t[k])
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        builder.cx(t[k], s[0])
    for k in (2, 4, 6, 8, 10):
        builder.cx(t[k], s[1])
    for k in (4, 8):
        builder.cx(t[k], s[2])
    builder.cx(t[8], s[3])
    for k in range(10, 1, -1):
        builder.del_and(t[k - 1], z[11 - k], t[k])
    builder.cx(z[10], t[1])
    for k in range(11):
        pair = x[2 * k:2 * k + 2]
        builder.x(pair)
        builder.del_and(pair[0], pair[1], z[k])
        builder.x(pair)
    builder.free(z)
    builder.free(t)


def _cshift_left_zero_top(builder: km.CircuitBuilder, ctrl: km.q, reg: km.array, shift: int, active_len: int, inverse: bool = False) -> None:
    if not inverse:
        for j in range(active_len - 1, -1, -1):
            builder.cswap(ctrl, reg[j], reg[j + shift])
    else:
        for j in range(active_len):
            builder.cswap(ctrl, reg[j], reg[j + shift])


def _inc1(builder: km.CircuitBuilder, c: km.q, target: km.array, inverse: bool = False) -> None:
    w = len(target)
    if w == 0:
        return
    if w == 1:
        builder.cx(c, target[0])
        return
    if inverse:
        builder.x(target)
    car = builder.alloc_qubits(w - 1)
    builder.init_and(c, target[0], car[0])
    for k in range(1, w - 1):
        builder.init_and(car[k - 1], target[k], car[k])
    builder.cx(car[w - 2], target[w - 1])
    for k in range(w - 2, 0, -1):
        builder.del_and(car[k - 1], target[k], car[k])
        builder.cx(car[k - 1], target[k])
    builder.del_and(c, target[0], car[0])
    builder.cx(c, target[0])
    builder.free(car)
    if inverse:
        builder.x(target)


def _cadd_gidney_zero_scratch(builder: km.CircuitBuilder, ctrl: km.q, a: km.array, b: km.array, shift_left: int = 0) -> None:
    b_sub = b[shift_left:]
    n = len(b_sub)
    na = min(len(a), n)
    if n == 0 or na == 0:
        return
    if n == 1:
        builder.ccx(ctrl, a[0], b_sub[0])
        return

    n_lo = na if na < n else n - 1
    c_lo = builder.alloc_qubits(n_lo)

    builder.init_and(a[0], b_sub[0], c_lo[0])
    for k in range(1, n_lo):
        cin = c_lo[k - 1]
        cout = c_lo[k]
        builder.cx(cin, a[k])
        builder.cx(cin, b_sub[k])
        builder.init_and(a[k], b_sub[k], cout)
        builder.cx(cin, cout)

    if na == n:
        cin = c_lo[n - 2]
        builder.cx(cin, a[n - 1])
        builder.ccx(ctrl, a[n - 1], b_sub[n - 1])
        builder.cx(cin, a[n - 1])
    else:
        n_hi = n - na
        if n_hi == 1:
            builder.ccx(ctrl, c_lo[na - 1], b_sub[n - 1])
        else:
            c_hi = builder.alloc_qubits(n_hi - 1)
            builder.init_and(ctrl, c_lo[na - 1], c_hi[0])
            for j in range(n_hi - 2):
                builder.init_and(c_hi[j], b_sub[na + j], c_hi[j + 1])
            builder.ccx(c_hi[n_hi - 2], b_sub[n - 2], b_sub[n - 1])
            builder.cx(c_hi[n_hi - 2], b_sub[n - 2])
            for j in range(n_hi - 3, -1, -1):
                builder.del_and(c_hi[j], b_sub[na + j], c_hi[j + 1])
                builder.cx(c_hi[j], b_sub[na + j])
            builder.del_and(ctrl, c_lo[na - 1], c_hi[0])
            builder.free(c_hi)

    for k in range(n_lo - 1, 0, -1):
        cin = c_lo[k - 1]
        cout = c_lo[k]
        builder.cx(cin, cout)
        builder.del_and(a[k], b_sub[k], cout)
        builder.cx(cin, b_sub[k])
        builder.ccx(ctrl, a[k], b_sub[k])
        builder.cx(cin, a[k])

    builder.del_and(a[0], b_sub[0], c_lo[0])
    builder.ccx(ctrl, a[0], b_sub[0])
    builder.free(c_lo)


def _csub_gidney_zero_scratch(builder: km.CircuitBuilder, ctrl: km.q, a: km.array, b: km.array, shift_left: int = 0) -> None:
    b_sub = b[shift_left:]
    builder.x(b_sub)
    _cadd_gidney_zero_scratch(builder, ctrl, a, b_sub, shift_left=0)
    builder.x(b_sub)


def _mul_rows(builder: km.CircuitBuilder, inverse: bool, mul_bits, mult: km.array, target_work: km.array, W: int, G: int, drop: int, m_min: int) -> None:
    p = len(mult)
    add_w = len(target_work) - 1
    order = range(len(mul_bits) - 1, m_min - 1, -1) if inverse else range(m_min, len(mul_bits))
    for m in order:
        sh = W - G - m - drop
        if sh >= p:
            continue
        if sh >= 0:
            lo = sh
            shift_left = 0
            width = min(p - lo, add_w)
            src = mult[lo:lo + width]
        else:
            lo = 0
            shift_left = -sh
            width = min(p, add_w - shift_left)
            src = mult[:width]
        if width <= 0:
            continue
        if inverse:
            _cadd_gidney_zero_scratch(builder, mul_bits[m], src, target_work, shift_left=shift_left)
        else:
            _csub_gidney_zero_scratch(builder, mul_bits[m], src, target_work, shift_left=shift_left)


def _qrom_range_init(builder: km.CircuitBuilder, table: list[int], address: km.array, target: km.array, lo: int, hi: int) -> None:
    tw = len(target)
    with builder.unary_iteration(address, address_values=range(lo, hi)) as cursor:
        for idx, ctrl in cursor:
            val = table[idx]
            if val:
                for bit in range(tw):
                    if (val >> bit) & 1:
                        builder.cx(ctrl, target[bit])


def compile_invsqrt(mode: str = "best") -> tuple[km.Circuit, dict]:
    cfg = PRESETS[mode]
    K, FP, G = cfg["K"], cfg["FP"], cfg["G"]
    a1_drop, a2_drop, m2_min, m1_min = cfg["a1_drop"], cfg["a2_drop"], cfg["m2_min"], cfg["m1_min"]

    a0s, a1s_sh, a2s_sh = fit_minimax_tables(K, FP, G, a1_drop, a2_drop, m2_min, m1_min)
    all_x_ratio, worst_x, max_m2, max_p1 = verify_all_inputs(K, FP, G, a1_drop, a2_drop, m2_min, m1_min, a0s, a1s_sh, a2s_sh)
    assert all_x_ratio < 1.0, f"Preset {mode} exceeded tolerance: {all_x_ratio}"

    W = WIDTH - K
    F = FP + NP
    w_a0 = max(1, max(a0s).bit_length())
    w_a1 = max(1, max(a1s_sh).bit_length())
    w_a2 = max(1, max(a2s_sh).bit_length())

    bw2 = max(1, max_m2.bit_length())
    a1_hi_min = min(v >> bw2 for v in a1s_sh) if bw2 < w_a1 else 0
    use_guard2 = (w_a1 > bw2 + 1) and (a1_hi_min >= 1)

    bw1_total = max(1, max_p1.bit_length())
    bw1_lo = max(1, bw1_total - G)
    a0_hi_min = min(v >> bw1_lo for v in a0s) if bw1_lo < w_a0 else 0
    use_guard1 = (w_a0 > bw1_lo + 1) and (a0_hi_min >= 1)

    lo, hi = 1 << (K - 2), 1 << K
    def enc_a0(v): return (v & ((1 << bw1_lo) - 1)) | (((v >> bw1_lo) - 1) << bw1_lo) if use_guard1 else v
    def enc_a1(v): return (v & ((1 << bw2) - 1)) | (((v >> bw2) - 1) << bw2) if use_guard2 else v

    table = [0] * (1 << K)
    for idx in range(len(a0s)):
        table[lo + idx] = enc_a0(a0s[idx]) | (enc_a1(a1s_sh[idx]) << w_a0) | (a2s_sh[idx] << (w_a0 + w_a1))

    builder = km.CircuitBuilder()
    x = builder.create_quantum_register(WIDTH, name="x")
    s = builder.alloc_qubits(4)

    _xor_leading_zero_pairs(builder, x, s)
    _cshift_left_zero_top(builder, s[0], x, shift=2, active_len=20, inverse=False)
    _cshift_left_zero_top(builder, s[1], x, shift=4, active_len=18, inverse=False)
    _cshift_left_zero_top(builder, s[2], x, shift=8, active_len=14, inverse=False)
    _cshift_left_zero_top(builder, s[3], x, shift=16, active_len=6, inverse=False)

    nu = x[:W]
    P_lo = builder.alloc_qubits(w_a0)
    a1r = builder.alloc_qubits(w_a1)
    a2r = builder.alloc_qubits(w_a2)
    t012 = km.array(list(P_lo) + list(a1r) + list(a2r))
    _qrom_range_init(builder, table, x[W:], t012, lo, hi)

    if use_guard2:
        c2 = builder.alloc_qubits(1)
        builder.x(c2[0])
        a1_work = km.array(list(a1r[:bw2]) + [c2[0]])
        _mul_rows(builder, False, nu, a2r, a1_work, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
        _inc1(builder, c2[0], a1r[bw2:], inverse=False)
    else:
        _mul_rows(builder, False, nu, a2r, a1r, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)

    greg = builder.alloc_qubits(G) if G > 0 else km.array([])
    if G > 0:
        builder.x(greg[G - 1])

    if use_guard1:
        c1 = builder.alloc_qubits(1)
        builder.x(c1[0])
        P_work = km.array(list(greg) + list(P_lo[:bw1_lo]) + [c1[0]])
        _mul_rows(builder, False, nu, a1r, P_work, W, G=G, drop=a1_drop, m_min=m1_min)
        _inc1(builder, c1[0], P_lo[bw1_lo:], inverse=False)
    else:
        P_work = km.array(list(greg) + list(P_lo))
        _mul_rows(builder, False, nu, a1r, P_work, W, G=G, drop=a1_drop, m_min=m1_min)

    n_hi = F - w_a0
    P_hi = builder.alloc_qubits(n_hi) if n_hi > 0 else km.array([])
    P_act = km.array(list(P_lo) + list(P_hi))

    _cshift_left_zero_top(builder, s[0], P_act, shift=1, active_len=w_a0, inverse=False)
    _cshift_left_zero_top(builder, s[1], P_act, shift=2, active_len=w_a0 + 1, inverse=False)
    _cshift_left_zero_top(builder, s[2], P_act, shift=4, active_len=w_a0 + 3, inverse=False)
    _cshift_left_zero_top(builder, s[3], P_act, shift=8, active_len=min(w_a0 + 2, F - 8), inverse=False)

    for j in range(F):
        builder.z_pow(P_act[j], Fraction(2) ** (j - F + 1))

    _cshift_left_zero_top(builder, s[3], P_act, shift=8, active_len=min(w_a0 + 2, F - 8), inverse=True)
    _cshift_left_zero_top(builder, s[2], P_act, shift=4, active_len=w_a0 + 3, inverse=True)
    _cshift_left_zero_top(builder, s[1], P_act, shift=2, active_len=w_a0 + 1, inverse=True)
    _cshift_left_zero_top(builder, s[0], P_act, shift=1, active_len=w_a0, inverse=True)
    if n_hi > 0:
        builder.free(P_hi)

    if use_guard1:
        _inc1(builder, c1[0], P_lo[bw1_lo:], inverse=True)
        _mul_rows(builder, True, nu, a1r, P_work, W, G=G, drop=a1_drop, m_min=m1_min)
        builder.x(c1[0])
        builder.free(c1)
    else:
        _mul_rows(builder, True, nu, a1r, P_work, W, G=G, drop=a1_drop, m_min=m1_min)

    if G > 0:
        builder.x(greg[G - 1])
        builder.free(greg)

    if use_guard2:
        _inc1(builder, c2[0], a1r[bw2:], inverse=True)
        _mul_rows(builder, True, nu, a2r, a1_work, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
        builder.x(c2[0])
        builder.free(c2)
    else:
        _mul_rows(builder, True, nu, a2r, a1r, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)

    builder.del_lookup(table=table, address=x[W:], target=t012)
    builder.free(a2r)
    builder.free(a1r)
    builder.free(P_lo)

    _cshift_left_zero_top(builder, s[3], x, shift=16, active_len=6, inverse=True)
    _cshift_left_zero_top(builder, s[2], x, shift=8, active_len=14, inverse=True)
    _cshift_left_zero_top(builder, s[1], x, shift=4, active_len=18, inverse=True)
    _cshift_left_zero_top(builder, s[0], x, shift=2, active_len=20, inverse=True)
    _xor_leading_zero_pairs(builder, x, s)
    builder.free(s)

    c = builder.finish_circuit()
    st = c.operation_statistics()
    toff = st.num_toffoli_like
    zrot = st.num_z_pow(min_clifford_hierarchy_level=4)
    tg = st.z_pow_clifford_hierarchy_counts.get(3, 0)
    t_eq = toff + 0.25 * tg + zrot * 6.82
    cost = c.num_qubits * t_eq
    return c, {
        "mode": mode,
        "qubits": c.num_qubits,
        "toffoli_like": toff,
        "z_pow_l4_plus": zrot,
        "t_equiv": round(t_eq, 2),
        "cost": round(cost, 2),
        "improvement_vs_ref": round(REF_COST / cost, 4),
        "all_3133452_worst_ratio": round(all_x_ratio, 5),
        "worst_x": worst_x,
        "dims": (w_a0, w_a1, w_a2, bw1_lo, bw2),
    }


def verify_circuit_simulator(c: km.Circuit, shots: int = 256, worst_x: int = 1) -> tuple[bool, float]:
    rng = random.Random(20261225)
    corners = [1, 2, 3, 4, 7, 15, 16, 63, 64, 65, 255, 256, 1023, 1024, 65535, 65536, 1048576, worst_x, MAX_X]
    xs = corners + [rng.randint(1, MAX_X) for _ in range(max(0, shots - len(corners)))]
    sim = km.Simulator(batch_size=len(xs))
    sim.use_same_registers_as(c)
    for k, xv in enumerate(xs):
        sim.write_within_shot("x", k, xv)
    sim.do(c)
    max_ratio = 0.0
    for k, xv in enumerate(xs):
        assert sim.read_within_shot("x", k, out=int) == xv, f"Input register x corrupted at x={xv}"
        for qi in range(WIDTH, c.num_qubits):
            assert sim.read_within_shot(km.q(qi), k, out=int) == 0, f"Dirty ancilla q{qi} at x={xv}"
        ph_turn = (float(sim.read_shot_phase(k)) / 2.0) % 1.0
        exact = 1.0 / math.sqrt(xv)
        err = abs(((ph_turn - exact + 0.5) % 1.0) - 0.5)
        max_ratio = max(max_ratio, err / ((2.0 ** -24) * exact))
    return max_ratio < 1.0, max_ratio


def main():
    ap = argparse.ArgumentParser(description="Compile & verify pilot-vqcc-compiler invsqrt circuit.")
    ap.add_argument("--mode", choices=list(PRESETS.keys()), default="best")
    ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--export", type=str, default="", help="Optional path to export serialized kickmix circuit.")
    args = ap.parse_args()

    c, info = compile_invsqrt(args.mode)
    ok, sim_ratio = verify_circuit_simulator(c, shots=args.shots, worst_x=info["worst_x"])
    assert ok, f"Simulator verification failed: {sim_ratio}"
    print(f"MODE={info['mode']} Q={info['qubits']} Toff={info['toffoli_like']} Zrot={info['z_pow_l4_plus']} "
          f"Teq={info['t_equiv']} cost={info['cost']} SCORE={info['improvement_vs_ref']:.3f}x "
          f"all_3.13M_ratio={info['all_3133452_worst_ratio']} SIM({args.shots}_shots)=PASS({sim_ratio:.5f})")
    if args.export:
        with open(args.export, "w", encoding="utf-8") as f:
            f.write(str(c))
        print(f"Exported kickmix circuit to {args.export} ({len(str(c))} bytes)")


if __name__ == "__main__":
    main()
