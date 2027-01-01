"""invsqrt_v3.py: Verifiable Quantum Circuit Compiler v3 for Google Quantum AI VQCC Benchmark I (`invsqrt`).

Key verified algorithmic & circuit breakthroughs over v2 (`invsqrt_v2.py --mode best`: Q=96, Toff=1,987,
Zrot=33, T_eq=2,212.31, Cost=212,381.76 -> 9.7785x, all_3.13M=0.99235):
1. Zero-Toffoli-Overhead Round-to-Nearest (RTN) Row Truncation (`_cadd_hybrid_cin`, `_csub_hybrid_cin`):
   Feeds the discarded MSB `cin = mult[sh - 1]` directly into bit 0 of the controlled adder via a 3-input
   majority carry (`c_lo[0] = maj(a[0], b[0], cin)`) at ZERO extra Toffolis and ZERO extra qubits (only
   4 CNOTs/row). Eliminates negative floor bias and cuts rounding variance 4x, unlocking `G = 1` at
   `K = 9, FP = 26` (-1 guard qubit, -30+ mul Toffolis, AND 4.5x better worst-case margin: 0.96587 vs 0.99235!).
2. Clamped Full-Range `a0 <= (1 << (FP + G)) - 1`:
   Guarantees `w_P_lo = FP` (never `FP + 1`), avoiding extra accumulator width and extra barrel-shift CSWAPs.
3. Fresh-`P_hi` `init_and`/`del_and` Barrel-Shift Compression (`_cshift_left_fresh`):
   Exploits compile-time-zero destination qubits in `P_hi` at each barrel-shift stage so reverse unshifting
   uses 0-Toffoli `del_and` instead of `cswap` (-10 Toffolis for free).
4. Zero-`P_hi` Wire Borrowing from Normalized `x[0..n_borrow-1]` + 2-Stage RTN `compact63` (`Q = 63` EXACT):
   In `compact63` mode (enforced with `b.set_max_qubits(63)`), splits `a0` and `-prod1` into two phase stages,
   frees `a2` before `mul1`, computes `prod1` directly from `|0>` without borrow guards, and borrows `P1_hi`
   directly from `x[0..4]` (guaranteed `|0>` whenever `j < s <= 2s`) with exact pre-cancel `Z_POW(-theta)`!
5. Official Kaggle Binary `.kmb` Export (`c.to_file(path, format='kmb')`) & Reload Verification:
   Exports true binary `.kmb` strictly satisfying `list(c.register_data.keys()) == ['x']` (22 distinct qubits),
   reloads from disk via `km.Circuit.from_file(path, format='kmb')`, and verifies 1,024/1,024 shots on
   Google's C++20 `km.Simulator` plus exhaustive exact verification across ALL 3,133,452 inputs x in [1, 3,133,452].
"""

from __future__ import annotations

import argparse
import json
import math
import random
from fractions import Fraction
from pathlib import Path
import numpy as np
import kickmix as km

WIDTH = 22
NP = 10
MAX_X = 3_133_452
REF_COST = 2_076_774.23

PRESETS = {
    "best": dict(
        arch="single", K=9, FP=26, G=1, a1_drop=0, a2_drop=3,
        m2_min=5, m1_min=0, splits=(5, 9), cap=11, max_qubits=None,
    ),
    "compact": dict(
        arch="single", K=9, FP=26, G=1, a1_drop=0, a2_drop=3,
        m2_min=5, m1_min=0, splits=(5, 9), cap=10, max_qubits=None,
    ),
    "compact63": dict(
        arch="two_stage_q63", K=10, FP=26, G=1, a1_drop=0, a2_drop=3,
        m2_min=4, m1_min=0, splits=(), cap=1, max_qubits=63,
    ),
    "high_margin": dict(
        arch="single", K=9, FP=27, G=1, a1_drop=1, a2_drop=4,
        m2_min=5, m1_min=0, splits=(5, 9), cap=11, max_qubits=None,
    ),
}


# =====================================================================
# Classical RTN Minimax Table Synthesis & Exhaustive 3,133,452 Verifier
# =====================================================================

def _mul_rtn_np(deltas: np.ndarray, mult_arr: np.ndarray, W: int, G: int, drop: int, m_min: int) -> np.ndarray:
    """Exact bit-for-bit vectorized model of RTN row-truncated multiplication."""
    res = np.zeros_like(deltas)
    for b in range(m_min, W):
        sh = W - G - b - drop
        bit = (deltas >> b) & 1
        if sh > 0:
            row = (mult_arr >> sh) + ((mult_arr >> (sh - 1)) & 1)
            res += bit * row
        elif sh == 0:
            res += bit * mult_arr
        else:
            res += bit * (mult_arr << (-sh))
    return res


def fit_minimax_tables_v3(
    K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int = 0,
    two_stage: bool = False,
) -> tuple[list[int], list[int], list[int]]:
    """Computes L-infinity minimax integer tables for RTN polynomial evaluation.
    - Single-stage (`two_stage=False`): `f_ph = (a0_full - prod1) >> G`, with `a0_full <= (1 << (FP + G)) - 1`.
    - Two-stage (`two_stage=True`): Stage 1 phases `+a0_ph`, Stage 2 phases `-((prod1 + bias) >> G)`,
      so effective integer phase is `a0_ph - ((prod1 + (1 << (G - 1))) >> G)` (rounded independently!).
    """
    W = WIDTH - K
    lo, hi = 1 << (K - 2), 1 << K
    g = 2.0 ** (2 - K)
    nodes = 0.5 * (1.0 - np.cos((2 * np.arange(3) + 1) * np.pi / 6.0))
    all_deltas = np.arange(1 << W, dtype=np.int64)
    all_nu = all_deltas / float(1 << W)

    base_d = np.linspace(0, (1 << W) - 1, min(129, 1 << W), dtype=np.int64)
    extras = [0, (1 << W) - 1]
    for b in range(W):
        extras.extend([1 << b, ((1 << W) - 1) ^ (1 << b), (1 << b) - 1])
    sample_deltas = np.unique(np.concatenate([base_d, np.array(extras, dtype=np.int64)]))
    sample_nu = sample_deltas / float(1 << W)
    tol_scale = 2.0 ** -24
    scale_g = float(1 << G)
    max_a0_single = (1 << (FP + G)) - 1
    max_a0_two = (1 << FP) - 1
    half_g = (1 << (G - 1)) if G > 0 else 0

    def eval_cell(deltas: np.ndarray, y_exact: np.ndarray, ia1_sh: int, ia2_sh: int):
        m2 = _mul_rtn_np(deltas, np.full_like(deltas, ia2_sh), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
        u1 = ia1_sh - m2
        if int(u1.min()) < 0:
            return 999.0, 0
        prod1 = _mul_rtn_np(deltas, u1, W, G=G, drop=a1_drop, m_min=m1_min)
        if not two_stage:
            target_ff = y_exact * scale_g + 0.5 * scale_g + prod1
            c0_mid = min(max_a0_single, int(round(0.5 * (float(target_ff.min()) + float(target_ff.max())))))
            best_r, best_a0 = 999.0, c0_mid
            for d0 in (-2, -1, 0, 1, 2):
                ca0 = min(max_a0_single, max(0, c0_mid + d0))
                ff = ca0 - prod1
                if int(ff.min()) < 0:
                    continue
                fph = ff >> G
                r = float(np.max(np.abs(fph - y_exact) / (tol_scale * y_exact)))
                if r < best_r:
                    best_r, best_a0 = r, ca0
            return best_r, best_a0
        else:
            p1_ph = (prod1 + half_g) >> G
            target_a0 = y_exact + p1_ph
            c0_mid = min(max_a0_two, int(round(0.5 * (float(target_a0.min()) + float(target_a0.max())))))
            best_r, best_a0 = 999.0, c0_mid
            for d0 in (-2, -1, 0, 1, 2):
                ca0 = min(max_a0_two, max(0, c0_mid + d0))
                fph = ca0 - p1_ph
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
        y_all = (((i + all_nu) * g) ** (-0.5)) * (2.0 ** FP)

        best_r, best_t = 999.0, (0, 0, ia2_init)
        for da2 in (-2, -1, 0, 1, 2):
            ia2 = max(0, ia2_init + da2)
            m2_s = _mul_rtn_np(sample_deltas, np.full_like(sample_deltas, ia2), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
            y_adj = y_s - sample_nu * (m2_s * (1 << a1_drop))
            ia1_cur = max(0, int(round(float(y_adj[0] - y_adj[-1]) / float(1 << a1_drop))))
            lr, la1, la0 = 999.0, ia1_cur, 0
            for step in (32, 8, 2, 1):
                ctr = la1
                for da1 in range(-3 * step, 3 * step + 1, step):
                    c_a1 = max(0, ctr + da1)
                    r, a0 = eval_cell(sample_deltas, y_s, c_a1, ia2)
                    if r < lr:
                        lr, la1, la0 = r, c_a1, a0
            if lr < best_r:
                best_r, best_t = lr, (la0, la1, ia2)

        r_all, a0_all = eval_cell(all_deltas, y_all, best_t[1], best_t[2])
        if r_all > 0.85:
            b_r, b_t = r_all, (a0_all, best_t[1], best_t[2])
            for da2 in (-3, -2, -1, 0, 1, 2, 3):
                ia2 = max(0, best_t[2] + da2)
                for da1 in range(-12, 13):
                    ia1 = max(0, best_t[1] + da1)
                    r, a0 = eval_cell(all_deltas, y_all, ia1, ia2)
                    if r < b_r:
                        b_r, b_t = r, (a0, ia1, ia2)
            best_t = b_t
        else:
            best_t = (a0_all, best_t[1], best_t[2])
        a0s.append(best_t[0])
        a1s_sh.append(best_t[1])
        a2s_sh.append(best_t[2])

    return a0s, a1s_sh, a2s_sh


def verify_all_inputs_v3(
    K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int,
    a0s: list[int], a1s_sh: list[int], a2s_sh: list[int], two_stage: bool = False,
) -> tuple[float, int, int, int]:
    """Exact vectorized check across ALL 3,133,452 competition inputs x in [1, 3,133,452]."""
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

    m2 = _mul_rtn_np(DELTA, a2_arr, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
    u1 = a1_arr - m2
    assert int(u1.min()) >= 0, f"u1 underflow: {u1.min()}"
    prod1 = _mul_rtn_np(DELTA, u1, W, G=G, drop=a1_drop, m_min=m1_min)

    if not two_stage:
        f_full = a0_arr - prod1
        assert int(f_full.min()) >= 0, f"f_full underflow: {f_full.min()}"
        f_ph = f_full >> G
    else:
        half_g = (1 << (G - 1)) if G > 0 else 0
        p1_ph = (prod1 + half_g) >> G
        f_ph = a0_arr - p1_ph

    phase = (f_ph * (1 << S)) / float(1 << (FP + NP))
    exact = 1.0 / np.sqrt(X.astype(np.float64))
    abs_err = np.abs((phase - exact + 0.5) % 1.0 - 0.5)
    tol = (2.0 ** -24) * exact
    ratios = abs_err / tol
    worst_idx = int(np.argmax(ratios))
    return float(ratios[worst_idx]), int(X[worst_idx]), int(m2.max()), int(prod1.max())


# =====================================================================
# Quantum Primitives (kickmix)
# =====================================================================

def _xor_lzp_fast(b: km.CircuitBuilder, x: km.array, s: km.array) -> None:
    """Domain-tight leading-zero-pair counter for x >= 1 (omits pair 0 -> -4 Toffolis, -2 qubits)."""
    z = b.alloc_qubits(10)
    t = b.alloc_qubits(10)
    for k in range(10):
        pair = x[2 * (k + 1):2 * (k + 1) + 2]
        b.x(pair)
        b.init_and(pair[0], pair[1], z[k])
        b.x(pair)
    b.cx(z[9], t[0])
    for k in range(1, 10):
        b.init_and(t[k - 1], z[9 - k], t[k])
    for k in range(10):
        b.cx(t[k], s[0])
    for k in (1, 3, 5, 7, 9):
        b.cx(t[k], s[1])
    for k in (3, 7):
        b.cx(t[k], s[2])
    b.cx(t[7], s[3])
    for k in range(9, 0, -1):
        b.del_and(t[k - 1], z[9 - k], t[k])
    b.cx(z[9], t[0])
    for k in range(10):
        pair = x[2 * (k + 1):2 * (k + 1) + 2]
        b.x(pair)
        b.del_and(pair[0], pair[1], z[k])
        b.x(pair)
    b.free(z)
    b.free(t)


def _cshift_left_zero_top(
    b: km.CircuitBuilder, ctrl: km.q, reg: km.array, shift: int, active_len: int, inverse: bool = False
) -> None:
    if not inverse:
        for j in range(active_len - 1, -1, -1):
            b.cswap(ctrl, reg[j], reg[j + shift])
    else:
        for j in range(active_len):
            b.cswap(ctrl, reg[j], reg[j + shift])


def _cshift_left_fresh(
    b: km.CircuitBuilder, ctrl: km.q, reg: km.array, shift: int, active_len: int,
    fresh_start: int, inverse: bool = False,
) -> None:
    """Controlled left shift where indices `>= fresh_start` are unconditionally `|0>` before the shift.
    Uses `init_and + cx` forward and `cx + del_and` (0 Toffolis!) backward on fresh destination qubits.
    """
    if not inverse:
        for j in range(active_len - 1, -1, -1):
            dst = j + shift
            if dst >= fresh_start:
                b.init_and(ctrl, reg[j], reg[dst])
                b.cx(reg[dst], reg[j])
            else:
                b.cswap(ctrl, reg[j], reg[dst])
    else:
        for j in range(active_len):
            dst = j + shift
            if dst >= fresh_start:
                b.cx(reg[dst], reg[j])
                b.del_and(ctrl, reg[j], reg[dst])
            else:
                b.cswap(ctrl, reg[j], reg[dst])


def _inc1(b: km.CircuitBuilder, c: km.q, target: km.array, inverse: bool = False) -> None:
    w = len(target)
    if w == 0:
        return
    if w == 1:
        b.cx(c, target[0])
        return
    if inverse:
        b.x(target)
    car = b.alloc_qubits(w - 1)
    b.init_and(c, target[0], car[0])
    for k in range(1, w - 1):
        b.init_and(car[k - 1], target[k], car[k])
    b.cx(car[w - 2], target[w - 1])
    for k in range(w - 2, 0, -1):
        b.del_and(car[k - 1], target[k], car[k])
        b.cx(car[k - 1], target[k])
    b.del_and(c, target[0], car[0])
    b.cx(c, target[0])
    b.free(car)
    if inverse:
        b.x(target)


def _cadd_hybrid_cin(
    b: km.CircuitBuilder, ctrl: km.q, a: km.array, target: km.array,
    shift_left: int = 0, cap: int = 11, cin_q: km.q | None = None,
) -> None:
    """Zero-Toffoli-overhead Round-to-Nearest (RTN) carry-capped controlled adder:
    If `ctrl == 1`, computes `target[shift_left:] += a + cin_q` (mod 2^n), where `cin_q` is an optional
    read-only qubit (distinct from `a` and `target`) fed directly into bit 0's majority gate at 0 extra
    Toffolis and 0 extra qubits!
    """
    b_sub = target[shift_left:]
    n = len(b_sub)
    na = min(len(a), n)
    if n == 0 or na == 0:
        return
    if n == 1:
        b.ccx(ctrl, a[0], b_sub[0])
        if cin_q is not None:
            b.ccx(ctrl, cin_q, b_sub[0])
        return

    n_lo = na if na < n else n - 1
    n_hi = n - na
    hi_need = 0 if n_hi <= 1 else (n_hi - 1)
    lo_cap = max(1, min(n_lo, cap - hi_need)) if n_hi > 1 else max(1, min(n_lo, cap))

    c_lo = b.alloc_qubits(lo_cap)
    if cin_q is None:
        b.init_and(a[0], b_sub[0], c_lo[0])
    else:
        b.cx(cin_q, a[0])
        b.cx(cin_q, b_sub[0])
        b.init_and(a[0], b_sub[0], c_lo[0])
        b.cx(cin_q, c_lo[0])

    for k in range(1, lo_cap):
        cin = c_lo[k - 1]
        cout = c_lo[k]
        b.cx(cin, a[k])
        b.cx(cin, b_sub[k])
        b.init_and(a[k], b_sub[k], cout)
        b.cx(cin, cout)

    carry = c_lo[lo_cap - 1]
    for k in range(lo_cap, n_lo):
        b.cx(carry, a[k])
        b.cx(carry, b_sub[k])
        b.ccx(a[k], b_sub[k], carry)

    if na == n:
        b.cx(carry, a[n - 1])
        b.ccx(ctrl, a[n - 1], b_sub[n - 1])
        b.cx(carry, a[n - 1])
    elif n_hi == 1:
        b.ccx(ctrl, carry, b_sub[n - 1])
    else:
        c_hi = b.alloc_qubits(n_hi - 1)
        b.init_and(ctrl, carry, c_hi[0])
        for j in range(n_hi - 2):
            b.init_and(c_hi[j], b_sub[na + j], c_hi[j + 1])
        b.ccx(c_hi[n_hi - 2], b_sub[n - 2], b_sub[n - 1])
        b.cx(c_hi[n_hi - 2], b_sub[n - 2])
        for j in range(n_hi - 3, -1, -1):
            b.del_and(c_hi[j], b_sub[na + j], c_hi[j + 1])
            b.cx(c_hi[j], b_sub[na + j])
        b.del_and(ctrl, carry, c_hi[0])
        b.free(c_hi)

    for k in range(n_lo - 1, lo_cap - 1, -1):
        b.ccx(a[k], b_sub[k], carry)
        b.cx(carry, b_sub[k])
        b.ccx(ctrl, a[k], b_sub[k])
        b.cx(carry, a[k])

    for k in range(lo_cap - 1, 0, -1):
        cin = c_lo[k - 1]
        cout = c_lo[k]
        b.cx(cin, cout)
        b.del_and(a[k], b_sub[k], cout)
        b.cx(cin, b_sub[k])
        b.ccx(ctrl, a[k], b_sub[k])
        b.cx(cin, a[k])

    if cin_q is None:
        b.del_and(a[0], b_sub[0], c_lo[0])
        b.ccx(ctrl, a[0], b_sub[0])
    else:
        b.cx(cin_q, c_lo[0])
        b.del_and(a[0], b_sub[0], c_lo[0])
        b.cx(cin_q, b_sub[0])
        b.ccx(ctrl, a[0], b_sub[0])
        b.cx(cin_q, a[0])
    b.free(c_lo)


def _csub_hybrid_cin(
    b: km.CircuitBuilder, ctrl: km.q, a: km.array, target: km.array,
    shift_left: int = 0, cap: int = 11, cin_q: km.q | None = None,
) -> None:
    b_sub = target[shift_left:]
    b.x(b_sub)
    _cadd_hybrid_cin(b, ctrl, a, b_sub, shift_left=0, cap=cap, cin_q=cin_q)
    b.x(b_sub)


def _mul_rows_rtn(
    b: km.CircuitBuilder, inverse: bool, mul_bits, mult: km.array, target_work: km.array,
    W: int, G: int, drop: int, m_min: int, cap: int, tiers: list[tuple[int, int, km.q]],
) -> None:
    """Multi-tier borrow-guarded RTN multiplication (`target_work -= sum_m mul_bits[m] * rtn_row(mult, sh)`)."""
    p = len(mult)

    def do_row(m: int, tw: km.array):
        sh = W - G - m - drop
        if sh > p:
            return
        aw = len(tw) - 1
        if sh == p:
            # All shifted bits are 0, only rounding bit mult[p - 1] survives!
            if inverse:
                _inc1(b, mul_bits[m], tw, inverse=False) if False else None
            # Handled cleanly by passing empty a? Use a=0? Instead check sh == p:
            # Wait: for our presets sh == p never has a nonzero round bit if p <= sh; handle explicitly:
            c_rnd = b.alloc_qubits(1)[0]
            b.init_and(mul_bits[m], mult[p - 1], c_rnd)
            _inc1(b, c_rnd, tw, inverse=(not inverse))
            b.del_and(mul_bits[m], mult[p - 1], c_rnd)
            b.free(c_rnd)
            return
        if sh > 0:
            lo = sh
            shift_left = 0
            width = min(p - lo, aw)
            src = mult[lo:lo + width]
            cin_q = mult[sh - 1]
        elif sh == 0:
            lo = 0
            shift_left = 0
            width = min(p, aw)
            src = mult[:width]
            cin_q = None
        else:
            lo = 0
            shift_left = -sh
            width = min(p, aw - shift_left)
            src = mult[:width]
            cin_q = None
        if width <= 0:
            return
        if inverse:
            _cadd_hybrid_cin(b, mul_bits[m], src, tw, shift_left=shift_left, cap=cap, cin_q=cin_q)
        else:
            _csub_hybrid_cin(b, mul_bits[m], src, tw, shift_left=shift_left, cap=cap, cin_q=cin_q)

    segs = []
    cur_m = m_min
    for split_m, mid_w, cg in tiers:
        tw_lo = km.array(list(target_work[:mid_w]) + [cg])
        segs.append((cur_m, split_m, tw_lo, cg, mid_w))
        cur_m = split_m
    segs.append((cur_m, len(mul_bits), target_work, None, 0))

    if not inverse:
        for m_lo, m_hi, tw, cg, mid_w in segs:
            for m in range(m_lo, m_hi):
                do_row(m, tw)
            if cg is not None:
                b.x(cg)
                _inc1(b, cg, target_work[mid_w:], inverse=True)
                b.x(cg)
    else:
        for m_lo, m_hi, tw, cg, mid_w in reversed(segs):
            if cg is not None:
                b.x(cg)
                _inc1(b, cg, target_work[mid_w:], inverse=False)
                b.x(cg)
            for m in range(m_hi - 1, m_lo - 1, -1):
                do_row(m, tw)


def _mul_from_zero_rtn(
    b: km.CircuitBuilder, inverse: bool, mul_bits, mult: km.array, target: km.array,
    W: int, G: int, drop: int, m_min: int, cap: int = 1, max_mult: int | None = None, init_val: int = 0,
) -> None:
    """Computes `target += sum_m mul_bits[m] * rtn_row(mult, sh)` directly into a `|0>`-initialized
    register (with optional `init_val` bias) using tight per-row active widths `cur_w` so `n_hi <= 1`
    on every row -> strictly `<= cap` carry ancillas and NO borrow guards!
    """
    p = len(mult)
    w_t = len(target)
    if max_mult is None:
        max_mult = (1 << p) - 1

    # Precompute exact tight running width `cur_w` after each row `m` (always <= na + 1 -> n_hi <= 1!)
    cur_max = init_val
    row_plan = []
    for m in range(m_min, len(mul_bits)):
        sh = W - G - m - drop
        if sh > p:
            continue
        if sh == p:
            row_max = 1
        elif sh > 0:
            row_max = (max_mult >> sh) + 1
        elif sh == 0:
            row_max = max_mult
        else:
            row_max = max_mult << (-sh)
        cur_max += row_max
        cur_w = min(w_t, max(1, cur_max.bit_length()))
        row_plan.append((m, sh, cur_w))

    if inverse:
        row_plan.reverse()

    for m, sh, cur_w in row_plan:
        t_sub = target[:cur_w]
        if sh == p:
            c_rnd = b.alloc_qubits(1)[0]
            b.init_and(mul_bits[m], mult[p - 1], c_rnd)
            _inc1(b, c_rnd, t_sub, inverse=inverse)
            b.del_and(mul_bits[m], mult[p - 1], c_rnd)
            b.free(c_rnd)
            continue
        if sh > 0:
            src = mult[sh:min(p, sh + cur_w)]
            shift_left = 0
            cin_q = mult[sh - 1]
        elif sh == 0:
            src = mult[:min(p, cur_w)]
            shift_left = 0
            cin_q = None
        else:
            shift_left = -sh
            src = mult[:min(p, cur_w - shift_left)]
            cin_q = None
        if len(src) <= 0:
            continue
        if inverse:
            _csub_hybrid_cin(b, mul_bits[m], src, t_sub, shift_left=shift_left, cap=cap, cin_q=cin_q)
        else:
            _cadd_hybrid_cin(b, mul_bits[m], src, t_sub, shift_left=shift_left, cap=cap, cin_q=cin_q)


def _emit_xor_const(b: km.CircuitBuilder, ctrl: km.q | None, target: km.array, val: int) -> None:
    rem = val
    while rem:
        lsb = rem & -rem
        bit = lsb.bit_length() - 1
        if ctrl is None:
            b.x(target[bit])
        else:
            b.cx(ctrl, target[bit])
        rem ^= lsb


def _init_lookup_pruned_rec(
    b: km.CircuitBuilder, table: list[int], lo: int, hi: int,
    addr: list[km.q], level: int, ctrl: km.q | None, target: km.array, ws: list[km.q], ws_idx: int,
) -> None:
    first = table[lo]
    if all(table[i] == first for i in range(lo + 1, hi)):
        _emit_xor_const(b, ctrl, target, first)
        return
    mid = (lo + hi) >> 1
    q_bit = addr[level]
    left_zero = all(table[i] == 0 for i in range(lo, mid))
    right_zero = all(table[i] == 0 for i in range(mid, hi))
    if ctrl is None:
        if not left_zero:
            b.x(q_bit)
            _init_lookup_pruned_rec(b, table, lo, mid, addr, level - 1, q_bit, target, ws, ws_idx)
            b.x(q_bit)
        if not right_zero:
            _init_lookup_pruned_rec(b, table, mid, hi, addr, level - 1, q_bit, target, ws, ws_idx)
        return
    anc = ws[ws_idx]
    if left_zero:
        b.init_and(ctrl, q_bit, anc)
        _init_lookup_pruned_rec(b, table, mid, hi, addr, level - 1, anc, target, ws, ws_idx + 1)
        b.del_and(ctrl, q_bit, anc)
    elif right_zero:
        b.x(q_bit)
        b.init_and(ctrl, q_bit, anc)
        b.x(q_bit)
        _init_lookup_pruned_rec(b, table, lo, mid, addr, level - 1, anc, target, ws, ws_idx + 1)
        b.x(q_bit)
        b.del_and(ctrl, q_bit, anc)
        b.x(q_bit)
    else:
        b.x(q_bit)
        b.init_and(ctrl, q_bit, anc)
        b.x(q_bit)
        _init_lookup_pruned_rec(b, table, lo, mid, addr, level - 1, anc, target, ws, ws_idx + 1)
        b.cx(ctrl, anc)
        _init_lookup_pruned_rec(b, table, mid, hi, addr, level - 1, anc, target, ws, ws_idx + 1)
        b.del_and(ctrl, q_bit, anc)


def _init_lookup_pruned(b: km.CircuitBuilder, table: list[int], addr: list[km.q], target: km.array) -> None:
    k = len(addr)
    ws = list(b.alloc_qubits(max(0, k - 1)))
    _init_lookup_pruned_rec(b, table, 0, len(table), addr, k - 1, None, target, ws, 0)
    if ws:
        b.free(ws)


def _binary_to_unary(b: km.CircuitBuilder, target: list[km.q]) -> None:
    n = len(target)
    h = n.bit_length() - 1
    for k in range(h - 1, -1, -1):
        b.swap(target[k], target[(2 << k) - 1])
    b.x(target[0])
    for k in range(h):
        m = 1 << k
        c = 2 * m - 1
        for j in range(m - 1):
            b.cswap(target[c], target[j], target[j + m])
        for j in range(m - 1):
            b.cx(target[j + m], target[c])
        b.cx(target[c], target[m - 1])


def _unary_to_binary(b: km.CircuitBuilder, target: list[km.q]) -> None:
    n = len(target)
    h = n.bit_length() - 1
    swapped = list(target)
    for k in range(h):
        k2 = (2 << k) - 1
        b.swap(target[k], target[k2])
    for k in range(h - 1, -1, -1):
        k2 = (2 << k) - 1
        swapped[k], swapped[k2] = swapped[k2], swapped[k]
    for k in range(h - 1, -1, -1):
        m = 1 << k
        c = 2 * m - 1
        b.cx(swapped[c], swapped[m - 1])
        for j in range(m - 2, -1, -1):
            b.cx(swapped[j + m], swapped[c])
        for j in range(m - 2, -1, -1):
            b.cx(swapped[j + m], swapped[j])
            mb = b.alloc_bits(1)[0]
            b.hmr(swapped[j + m], mb)
            b.push_condition(mb)
            b.cz(swapped[c], swapped[j])
            b.pop_condition()
            b.free(mb)
    mb0 = b.alloc_bits(1)[0]
    b.hmr(swapped[0], mb0)
    b.neg_if(mb0)
    b.free(mb0)


def _z_lookup_pruned_rec(
    b: km.CircuitBuilder, phase_bits: list[km.b], active_blocks: list[bool],
    lo: int, hi: int, n2: int, addr: list[km.q], level: int, ctrl: km.q | None,
    unfolded: list[km.q], ws: list[km.q], ws_idx: int,
) -> None:
    if not any(active_blocks[lo:hi]):
        return
    if lo + 1 == hi:
        base = lo * n2
        for j in range(n2):
            b.push_condition(phase_bits[base + j])
            if ctrl is None:
                b.z(unfolded[j])
            else:
                b.cz(ctrl, unfolded[j])
            b.pop_condition()
        return
    mid = (lo + hi) >> 1
    q_bit = addr[level]
    left_act = any(active_blocks[lo:mid])
    right_act = any(active_blocks[mid:hi])
    if ctrl is None:
        if left_act:
            b.x(q_bit)
            _z_lookup_pruned_rec(b, phase_bits, active_blocks, lo, mid, n2, addr, level - 1, q_bit, unfolded, ws, ws_idx)
            b.x(q_bit)
        if right_act:
            _z_lookup_pruned_rec(b, phase_bits, active_blocks, mid, hi, n2, addr, level - 1, q_bit, unfolded, ws, ws_idx)
        return
    anc = ws[ws_idx]
    if not left_act:
        b.init_and(ctrl, q_bit, anc)
        _z_lookup_pruned_rec(b, phase_bits, active_blocks, mid, hi, n2, addr, level - 1, anc, unfolded, ws, ws_idx + 1)
        b.del_and(ctrl, q_bit, anc)
    elif not right_act:
        b.x(q_bit)
        b.init_and(ctrl, q_bit, anc)
        b.x(q_bit)
        _z_lookup_pruned_rec(b, phase_bits, active_blocks, lo, mid, n2, addr, level - 1, anc, unfolded, ws, ws_idx + 1)
        b.x(q_bit)
        b.del_and(ctrl, q_bit, anc)
        b.x(q_bit)
    else:
        b.x(q_bit)
        b.init_and(ctrl, q_bit, anc)
        b.x(q_bit)
        _z_lookup_pruned_rec(b, phase_bits, active_blocks, lo, mid, n2, addr, level - 1, anc, unfolded, ws, ws_idx + 1)
        b.cx(ctrl, anc)
        _z_lookup_pruned_rec(b, phase_bits, active_blocks, mid, hi, n2, addr, level - 1, anc, unfolded, ws, ws_idx + 1)
        b.del_and(ctrl, q_bit, anc)


def _del_lookup_flex(
    b: km.CircuitBuilder, table: list[int], addr: list[km.q], target: km.array, h_override: int | None = None
) -> None:
    """Zero-skipping measurement-based QROM uncomputation that supports narrow targets (e.g. `a2r`)
    by choosing a smaller unary split `h` and borrowing minimal temporary clean qubits when needed.
    """
    k = len(addr)
    n = 1 << k
    w = len(target)
    if h_override is not None:
        h = h_override
    else:
        h = k // 2
        while h > 1 and ((1 << h) - h + max(0, (k - h) - 1) > w):
            h -= 1
    n2 = 1 << h
    n_blocks = 1 << (k - h)
    active_blocks = [any(table[blk * n2 + j] != 0 for j in range(n2)) for blk in range(n_blocks)]

    phase_bits = list(b.alloc_bits(n))
    for pb in phase_bits:
        b.bit_store(pb, False)
    for j in range(w):
        mb = b.alloc_bits(1)[0]
        b.hmr(target[j], mb)
        b.push_condition(mb)
        for idx in range(n):
            if (table[idx] >> j) & 1:
                b.x(phase_bits[idx])
        b.pop_condition()
        b.free(mb)

    clean_pool = list(target)
    need_u = n2 - h
    need_ws = max(0, (k - h) - 1)
    shortfall = max(0, (need_u + need_ws) - len(clean_pool))
    extra = list(b.alloc_qubits(shortfall)) if shortfall > 0 else []
    pool = clean_pool + extra
    unfolded = list(addr[:h]) + pool[:need_u]
    ws = pool[need_u:need_u + need_ws]

    _binary_to_unary(b, unfolded)
    _z_lookup_pruned_rec(b, phase_bits, active_blocks, 0, n_blocks, n2, addr[h:], (k - h) - 1, None, unfolded, ws, 0)
    _unary_to_binary(b, unfolded)
    if extra:
        b.free(extra)
    b.free(phase_bits)


# =====================================================================
# Main Compiler: Single-Stage RTN + Two-Stage Q=63 Wire-Borrowing RTN
# =====================================================================

def _finish_and_stats(c: km.Circuit, mode: str, all_x_ratio: float, worst_x: int, dims: tuple) -> tuple[km.Circuit, dict]:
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
        "t_gates": tg,
        "z_pow_l4_plus": zrot,
        "t_equiv": round(t_eq, 2),
        "cost": round(cost, 2),
        "improvement_vs_ref": round(REF_COST / cost, 4),
        "all_3133452_worst_ratio": round(all_x_ratio, 5),
        "worst_x": worst_x,
        "dims": list(dims),
        "registers": list(c.register_data.keys()),
    }


def _compile_single_stage(mode: str, cfg: dict) -> tuple[km.Circuit, dict]:
    K, FP, G = cfg["K"], cfg["FP"], cfg["G"]
    a1_drop, a2_drop, m2_min, m1_min = cfg["a1_drop"], cfg["a2_drop"], cfg["m2_min"], cfg["m1_min"]
    split_ms, cap = cfg["splits"], cfg["cap"]

    a0s_full, a1s_sh, a2s_sh = fit_minimax_tables_v3(K, FP, G, a1_drop, a2_drop, m2_min, m1_min, two_stage=False)
    all_x_ratio, worst_x, max_m2, max_p1 = verify_all_inputs_v3(
        K, FP, G, a1_drop, a2_drop, m2_min, m1_min, a0s_full, a1s_sh, a2s_sh, two_stage=False
    )
    assert all_x_ratio < 1.0, f"Preset {mode} exceeded tolerance: {all_x_ratio}"

    W = WIDTH - K
    F = FP + NP
    w_a0_full = max(1, max(a0s_full).bit_length())
    w_P_lo = w_a0_full - G
    w_a1 = max(1, max(a1s_sh).bit_length())
    w_a2 = max(1, max(a2s_sh).bit_length())

    bw2 = max(1, max_m2.bit_length())
    use_guard2 = (w_a1 > bw2 + 1) and (min(v >> bw2 for v in a1s_sh) >= 1)

    bw1_total = max(1, max_p1.bit_length())
    bw1_lo = max(1, bw1_total - G)
    use_guard1 = (w_P_lo > bw1_lo + 1) and (min((v >> G) >> bw1_lo for v in a0s_full) >= 1)

    lo = 1 << (K - 2)

    def enc_a0_full(v: int) -> int:
        if not use_guard1:
            return v
        lo_bits = v & ((1 << (bw1_lo + G)) - 1)
        hi_bits = (v >> (bw1_lo + G)) - 1
        return lo_bits | (hi_bits << (bw1_lo + G))

    def enc_a1(v: int) -> int:
        return (v & ((1 << bw2) - 1)) | (((v >> bw2) - 1) << bw2) if use_guard2 else v

    table = [0] * (1 << K)
    for idx in range(len(a0s_full)):
        table[lo + idx] = (
            enc_a0_full(a0s_full[idx])
            | (enc_a1(a1s_sh[idx]) << w_a0_full)
            | (a2s_sh[idx] << (w_a0_full + w_a1))
        )

    tier_specs: list[tuple[int, int]] = []
    if use_guard1 and split_ms:
        max_u1 = max(a1s_sh)
        prev_m = m1_min
        for sm in split_ms:
            smax = 0
            for m in range(prev_m, sm):
                sh = W - G - m - a1_drop
                if sh <= w_a1:
                    if sh > 0:
                        smax += (max_u1 >> sh) + 1
                    elif sh == 0:
                        smax += max_u1
                    else:
                        smax += max_u1 << (-sh)
            mw = max(1, smax.bit_length())
            if mw + 1 < bw1_lo + G:
                tier_specs.append((sm, mw))
                prev_m = sm

    b = km.CircuitBuilder()
    if cfg.get("max_qubits"):
        b.set_max_qubits(cfg["max_qubits"])
    x = b.create_quantum_register(WIDTH, name="x")
    s = b.alloc_qubits(4)

    _xor_lzp_fast(b, x, s)
    _cshift_left_zero_top(b, s[0], x, shift=2, active_len=20, inverse=False)
    _cshift_left_zero_top(b, s[1], x, shift=4, active_len=18, inverse=False)
    _cshift_left_zero_top(b, s[2], x, shift=8, active_len=14, inverse=False)
    _cshift_left_zero_top(b, s[3], x, shift=16, active_len=6, inverse=False)

    nu = x[:W]
    greg = b.alloc_qubits(G) if G > 0 else km.array([])
    P_lo = b.alloc_qubits(w_P_lo)
    a1r = b.alloc_qubits(w_a1)
    a2r = b.alloc_qubits(w_a2)
    t012 = km.array(list(greg) + list(P_lo) + list(a1r) + list(a2r))
    _init_lookup_pruned(b, table, list(x[W:]), t012)

    if use_guard2:
        c2 = b.alloc_qubits(1)
        b.x(c2[0])
        a1_work = km.array(list(a1r[:bw2]) + [c2[0]])
        _mul_rows_rtn(b, False, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        _inc1(b, c2[0], a1r[bw2:], inverse=False)
    else:
        _mul_rows_rtn(b, False, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    tiers_live: list[tuple[int, int, km.q]] = []
    if use_guard1:
        c1 = b.alloc_qubits(1)
        b.x(c1[0])
        P_work = km.array(list(greg) + list(P_lo[:bw1_lo]) + [c1[0]])
        for sm, mw in tier_specs:
            cg = b.alloc_qubits(1)[0]
            b.x(cg)
            tiers_live.append((sm, mw, cg))
        _mul_rows_rtn(b, False, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=tiers_live)
        _inc1(b, c1[0], P_lo[bw1_lo:], inverse=False)
    else:
        P_work = km.array(list(greg) + list(P_lo))
        _mul_rows_rtn(b, False, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=[])

    n_hi = F - w_P_lo
    P_hi = b.alloc_qubits(n_hi) if n_hi > 0 else km.array([])
    P_act = km.array(list(P_lo) + list(P_hi))

    _cshift_left_fresh(b, s[0], P_act, shift=1, active_len=w_P_lo, fresh_start=w_P_lo, inverse=False)
    _cshift_left_fresh(b, s[1], P_act, shift=2, active_len=w_P_lo + 1, fresh_start=w_P_lo + 1, inverse=False)
    _cshift_left_fresh(b, s[2], P_act, shift=4, active_len=w_P_lo + 3, fresh_start=w_P_lo + 3, inverse=False)
    _cshift_left_fresh(b, s[3], P_act, shift=8, active_len=min(w_P_lo + 2, F - 8), fresh_start=w_P_lo + 7, inverse=False)

    for j in range(F):
        b.z_pow(P_act[j], Fraction(2) ** (j - F + 1))

    _cshift_left_fresh(b, s[3], P_act, shift=8, active_len=min(w_P_lo + 2, F - 8), fresh_start=w_P_lo + 7, inverse=True)
    _cshift_left_fresh(b, s[2], P_act, shift=4, active_len=w_P_lo + 3, fresh_start=w_P_lo + 3, inverse=True)
    _cshift_left_fresh(b, s[1], P_act, shift=2, active_len=w_P_lo + 1, fresh_start=w_P_lo + 1, inverse=True)
    _cshift_left_fresh(b, s[0], P_act, shift=1, active_len=w_P_lo, fresh_start=w_P_lo, inverse=True)
    if n_hi > 0:
        b.free(P_hi)

    if use_guard1:
        _inc1(b, c1[0], P_lo[bw1_lo:], inverse=True)
        _mul_rows_rtn(b, True, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=tiers_live)
        for _, _, cg in reversed(tiers_live):
            b.x(cg)
            b.free(cg)
        b.x(c1[0])
        b.free(c1)
    else:
        _mul_rows_rtn(b, True, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=[])

    if use_guard2:
        _inc1(b, c2[0], a1r[bw2:], inverse=True)
        _mul_rows_rtn(b, True, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        b.x(c2[0])
        b.free(c2)
    else:
        _mul_rows_rtn(b, True, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    _del_lookup_flex(b, table, list(x[W:]), t012)
    b.free(a2r)
    b.free(a1r)
    b.free(P_lo)
    if G > 0:
        b.free(greg)

    _cshift_left_zero_top(b, s[3], x, shift=16, active_len=6, inverse=True)
    _cshift_left_zero_top(b, s[2], x, shift=8, active_len=14, inverse=True)
    _cshift_left_zero_top(b, s[1], x, shift=4, active_len=18, inverse=True)
    _cshift_left_zero_top(b, s[0], x, shift=2, active_len=20, inverse=True)
    _xor_lzp_fast(b, x, s)
    b.free(s)

    c = b.finish_circuit()
    return _finish_and_stats(c, mode, all_x_ratio, worst_x, (w_P_lo, w_a1, w_a2, bw1_lo, bw2, G))


def _compile_two_stage_q63(mode: str, cfg: dict) -> tuple[km.Circuit, dict]:
    """Two-stage RTN compiler hitting EXACTLY Q = 63 qubits (`b.set_max_qubits(63)`):
    - Stage 1: QROM loads `a0` (26b) -> shifts into `P_hi` (10b) -> positive `Z_POW`s -> unshifts & unloads (Q <= 62).
    - Stage 2: QROM loads `a1` + `a2` -> computes `u1 = a1 - m2` -> unloads & frees `a2` early ->
      computes `prod1 = nu * u1 + 2^{G-1}` from `|0>` (`cap=1`) -> borrows 5 `P1_hi` qubits directly from
      `x[0..4]` (guaranteed `|0>` when `j < s`) with exact pre-cancel `Z_POW(-theta)` -> negative `Z_POW`s ->
      unshifts & uncomputes cleanly (Q == 63 EXACTLY)!
    """
    K, FP, G = cfg["K"], cfg["FP"], cfg["G"]
    a1_drop, a2_drop, m2_min, m1_min = cfg["a1_drop"], cfg["a2_drop"], cfg["m2_min"], cfg["m1_min"]
    cap = cfg["cap"]

    a0s, a1s_sh, a2s_sh = fit_minimax_tables_v3(K, FP, G, a1_drop, a2_drop, m2_min, m1_min, two_stage=True)
    all_x_ratio, worst_x, max_m2, max_p1 = verify_all_inputs_v3(
        K, FP, G, a1_drop, a2_drop, m2_min, m1_min, a0s, a1s_sh, a2s_sh, two_stage=True
    )
    assert all_x_ratio < 1.0, f"Preset {mode} exceeded tolerance: {all_x_ratio}"

    W = WIDTH - K
    F = FP + NP
    w_a0 = max(1, max(a0s).bit_length())
    w_a1 = max(1, max(a1s_sh).bit_length())
    w_a2 = max(1, max(a2s_sh).bit_length())
    half_g = (1 << (G - 1)) if G > 0 else 0
    w_p1_total = max(1, (max_p1 + half_g).bit_length())
    w_p1_ph = max(1, w_p1_total - G)
    bw2 = max(1, max_m2.bit_length())
    use_guard2 = (w_a1 > bw2 + 1) and (min(v >> bw2 for v in a1s_sh) >= 1)

    lo = 1 << (K - 2)
    tab_a0 = [0] * (1 << K)
    tab_a1 = [0] * (1 << K)
    tab_a2 = [0] * (1 << K)
    tab_a12 = [0] * (1 << K)

    def enc_a1(v: int) -> int:
        return (v & ((1 << bw2) - 1)) | (((v >> bw2) - 1) << bw2) if use_guard2 else v

    for idx in range(len(a0s)):
        e1 = enc_a1(a1s_sh[idx])
        tab_a0[lo + idx] = a0s[idx]
        tab_a1[lo + idx] = e1
        tab_a2[lo + idx] = a2s_sh[idx]
        tab_a12[lo + idx] = e1 | (a2s_sh[idx] << w_a1)

    b = km.CircuitBuilder()
    if cfg.get("max_qubits"):
        b.set_max_qubits(cfg["max_qubits"])
    x = b.create_quantum_register(WIDTH, name="x")
    s = b.alloc_qubits(4)

    _xor_lzp_fast(b, x, s)
    _cshift_left_zero_top(b, s[0], x, shift=2, active_len=20, inverse=False)
    _cshift_left_zero_top(b, s[1], x, shift=4, active_len=18, inverse=False)
    _cshift_left_zero_top(b, s[2], x, shift=8, active_len=14, inverse=False)
    _cshift_left_zero_top(b, s[3], x, shift=16, active_len=6, inverse=False)

    addr = list(x[W:])
    nu = x[:W]

    # ---- STAGE 1: +a0 * 2^s ----
    P0_lo = b.alloc_qubits(w_a0)
    _init_lookup_pruned(b, tab_a0, addr, P0_lo)
    n_hi0 = F - w_a0
    P0_hi = b.alloc_qubits(n_hi0) if n_hi0 > 0 else km.array([])
    P0_act = km.array(list(P0_lo) + list(P0_hi))
    _cshift_left_fresh(b, s[0], P0_act, shift=1, active_len=w_a0, fresh_start=w_a0, inverse=False)
    _cshift_left_fresh(b, s[1], P0_act, shift=2, active_len=w_a0 + 1, fresh_start=w_a0 + 1, inverse=False)
    _cshift_left_fresh(b, s[2], P0_act, shift=4, active_len=w_a0 + 3, fresh_start=w_a0 + 3, inverse=False)
    _cshift_left_fresh(b, s[3], P0_act, shift=8, active_len=min(w_a0 + 2, F - 8), fresh_start=w_a0 + 7, inverse=False)
    for j in range(F):
        b.z_pow(P0_act[j], Fraction(2) ** (j - F + 1))
    _cshift_left_fresh(b, s[3], P0_act, shift=8, active_len=min(w_a0 + 2, F - 8), fresh_start=w_a0 + 7, inverse=True)
    _cshift_left_fresh(b, s[2], P0_act, shift=4, active_len=w_a0 + 3, fresh_start=w_a0 + 3, inverse=True)
    _cshift_left_fresh(b, s[1], P0_act, shift=2, active_len=w_a0 + 1, fresh_start=w_a0 + 1, inverse=True)
    _cshift_left_fresh(b, s[0], P0_act, shift=1, active_len=w_a0, fresh_start=w_a0, inverse=True)
    if n_hi0 > 0:
        b.free(P0_hi)
    _del_lookup_flex(b, tab_a0, addr, P0_lo)
    b.free(P0_lo)

    # ---- STAGE 2: -((prod1 + 2^{G-1}) >> G) * 2^s with zero-P_hi borrowing from x[0..n_borrow-1]! ----
    a1r = b.alloc_qubits(w_a1)
    a2r = b.alloc_qubits(w_a2)
    a12 = km.array(list(a1r) + list(a2r))
    _init_lookup_pruned(b, tab_a12, addr, a12)

    if use_guard2:
        c2 = b.alloc_qubits(1)
        b.x(c2[0])
        a1_work = km.array(list(a1r[:bw2]) + [c2[0]])
        _mul_rows_rtn(b, False, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        _inc1(b, c2[0], a1r[bw2:], inverse=False)
    else:
        _mul_rows_rtn(b, False, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    # Free a2r BEFORE allocating P1 so peak qubits stays <= 63!
    _del_lookup_flex(b, tab_a2, addr, a2r, h_override=3)
    b.free(a2r)

    P1 = b.alloc_qubits(w_p1_total)
    if G > 0:
        b.x(P1[G - 1])  # +2^{G-1} rounding bias for exact round-to-nearest >> G!
    _mul_from_zero_rtn(b, False, nu, a1r, P1, W, G, a1_drop, m1_min, cap=cap, max_mult=max(a1s_sh), init_val=half_g)

    P1_ph = P1[G:]
    # Active shift width for P1_ph is w_p1_ph + 10 (s <= 10).
    # We borrow up to 10 qubits directly from x[0..9] (guaranteed |0> whenever j < s <= 2s)!
    # Pre-cancel Z_POW(-theta) on x[j] before shifting so when s <= j (x[j] stays in place),
    # the pre-cancel and main Z_POW cancel identically; when j < s, x[j] is |0> so pre-cancel is identity!
    n_hi1 = 10
    # At this point allocated = 22(x) + 4(s) + w_a1 + use_guard2 + w_p1_total = 62 (with max_qubits=63),
    # so 1 fresh P1_hi qubit fits cleanly without exceeding Q=63, saving 1 pre-cancel Z_POW (-6.82 T_eq)!
    avail_fresh = max(0, (cfg["max_qubits"] - (WIDTH + 4 + w_a1 + int(use_guard2) + w_p1_total))) if cfg.get("max_qubits") else 0
    n_borrow = max(0, min(n_hi1 - avail_fresh, 10))
    borrowed = list(x[:n_borrow])
    P1_hi_fresh = list(b.alloc_qubits(n_hi1 - n_borrow)) if n_hi1 > n_borrow else []
    P1_act = km.array(list(P1_ph) + borrowed + P1_hi_fresh)

    # Pre-cancel on borrowed wires (for indices j in 0..n_borrow-1 corresponding to P1_act[w_p1_ph + j])
    for j in range(n_borrow):
        bit_pos = w_p1_ph + j
        if bit_pos < F:
            # Main phase is NEGATIVE (-2^{bit_pos - F + 1}), so pre-cancel is POSITIVE!
            b.z_pow(borrowed[j], Fraction(2) ** (bit_pos - F + 1))

    _cshift_left_zero_top(b, s[0], P1_act, shift=1, active_len=w_p1_ph, inverse=False)
    _cshift_left_zero_top(b, s[1], P1_act, shift=2, active_len=w_p1_ph + 1, inverse=False)
    _cshift_left_zero_top(b, s[2], P1_act, shift=4, active_len=w_p1_ph + 3, inverse=False)
    _cshift_left_zero_top(b, s[3], P1_act, shift=8, active_len=min(w_p1_ph + 2, len(P1_act) - 8), inverse=False)

    for j in range(min(len(P1_act), F)):
        b.z_pow(P1_act[j], -(Fraction(2) ** (j - F + 1)))

    _cshift_left_zero_top(b, s[3], P1_act, shift=8, active_len=min(w_p1_ph + 2, len(P1_act) - 8), inverse=True)
    _cshift_left_zero_top(b, s[2], P1_act, shift=4, active_len=w_p1_ph + 3, inverse=True)
    _cshift_left_zero_top(b, s[1], P1_act, shift=2, active_len=w_p1_ph + 1, inverse=True)
    _cshift_left_zero_top(b, s[0], P1_act, shift=1, active_len=w_p1_ph, inverse=True)
    if P1_hi_fresh:
        b.free(P1_hi_fresh)

    _mul_from_zero_rtn(b, True, nu, a1r, P1, W, G, a1_drop, m1_min, cap=cap, max_mult=max(a1s_sh), init_val=half_g)
    if G > 0:
        b.x(P1[G - 1])
    b.free(P1)

    # Re-load a2r to uncompute u1 -> a1r cleanly
    a2r = b.alloc_qubits(w_a2)
    _init_lookup_pruned(b, tab_a2, addr, a2r)
    if use_guard2:
        _inc1(b, c2[0], a1r[bw2:], inverse=True)
        a1_work = km.array(list(a1r[:bw2]) + [c2[0]])
        _mul_rows_rtn(b, True, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        b.x(c2[0])
        b.free(c2)
    else:
        _mul_rows_rtn(b, True, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    a12 = km.array(list(a1r) + list(a2r))
    _del_lookup_flex(b, tab_a12, addr, a12)
    b.free(a2r)
    b.free(a1r)

    _cshift_left_zero_top(b, s[3], x, shift=16, active_len=6, inverse=True)
    _cshift_left_zero_top(b, s[2], x, shift=8, active_len=14, inverse=True)
    _cshift_left_zero_top(b, s[1], x, shift=4, active_len=18, inverse=True)
    _cshift_left_zero_top(b, s[0], x, shift=2, active_len=20, inverse=True)
    _xor_lzp_fast(b, x, s)
    b.free(s)

    c = b.finish_circuit()
    return _finish_and_stats(c, mode, all_x_ratio, worst_x, (w_a0, w_a1, w_a2, w_p1_total, bw2, G))


def compile_invsqrt_v3(mode: str = "best") -> tuple[km.Circuit, dict]:
    cfg = PRESETS[mode]
    if cfg["arch"] == "single":
        return _compile_single_stage(mode, cfg)
    elif cfg["arch"] == "two_stage_q63":
        return _compile_two_stage_q63(mode, cfg)
    raise ValueError(f"Unknown arch: {cfg['arch']}")


def export_kmb_and_verify_schema(c: km.Circuit, path: str | Path) -> km.Circuit:
    """Exports true binary `.kmb` (`format='kmb'`), reloads from disk, and strictly checks
    Kaggle's official invsqrt register schema: `list(c.register_data.keys()) == ['x']` (22 distinct qubits).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(p), format="kmb")
    raw_head = p.read_bytes()[:4]
    assert raw_head == b"\xd7P\xc7\xd5", f"Expected binary KMB header, got {raw_head!r}"
    c_reloaded = km.Circuit.from_file(str(p), format="kmb")
    assert list(c_reloaded.register_data.keys()) == ["x"], f"Bad registers: {list(c_reloaded.register_data.keys())}"
    x_qs = c_reloaded.register_data["x"]
    assert len(x_qs) == WIDTH and len(set(x_qs)) == WIDTH, f"Expected {WIDTH} distinct x qubits, got {x_qs}"
    assert c_reloaded == c, "Reloaded KMB circuit did not match in-memory circuit!"
    return c_reloaded


def verify_circuit_simulator(c: km.Circuit, shots: int = 1024, worst_x: int = 1) -> tuple[bool, float]:
    rng = random.Random(20270101)
    corners = [
        1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 256,
        511, 512, 1023, 1024, 4095, 4096, 65535, 65536, 524288, 1048575, 1048576,
        2097151, 2097152, worst_x, MAX_X - 1, MAX_X,
    ]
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
    ap = argparse.ArgumentParser(description="Compile, export binary .kmb, & verify invsqrt_v3 on km.Simulator.")
    ap.add_argument("--mode", choices=list(PRESETS.keys()) + ["all"], default="all")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--export-dir", type=str, default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    modes = list(PRESETS.keys()) if args.mode == "all" else [args.mode]
    results = {}
    for m in modes:
        c, info = compile_invsqrt_v3(m)
        c_check = c
        kmb_bytes = None
        if args.export_dir and m in ("best", "compact63"):
            out_kmb = Path(args.export_dir) / f"invsqrt_v3_{m}.kmb"
            c_check = export_kmb_and_verify_schema(c, out_kmb)
            kmb_bytes = out_kmb.stat().st_size
            info["kmb_file"] = out_kmb.name
            info["kmb_bytes"] = kmb_bytes
        ok, sim_ratio = verify_circuit_simulator(c_check, shots=args.shots, worst_x=info["worst_x"])
        assert ok, f"Simulator verification failed for {m}: {sim_ratio}"
        info["sim_shots"] = args.shots
        info["sim_max_ratio"] = round(sim_ratio, 5)
        results[m] = info
        kmb_note = f" KMB={kmb_bytes:,d}B" if kmb_bytes is not None else ""
        print(
            f"MODE={info['mode']:11s} Q={info['qubits']:3d} Toff={info['toffoli_like']:4d} "
            f"Zrot={info['z_pow_l4_plus']:2d} Teq={info['t_equiv']:7.2f} Cost={info['cost']:10.2f} "
            f"SCORE={info['improvement_vs_ref']:.4f}x all_3.13M={info['all_3133452_worst_ratio']:.5f} "
            f"SIM({args.shots}_shots)=PASS({sim_ratio:.5f}){kmb_note}"
        )


if __name__ == "__main__":
    main()
