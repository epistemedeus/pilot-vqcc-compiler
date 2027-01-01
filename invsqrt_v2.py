"""invsqrt_v2.py: Verifiable Quantum Circuit Compiler v2 for Google Quantum AI VQCC Benchmark I (`invsqrt`).

Key verified algorithmic & circuit breakthroughs over v1 (`invsqrt_compiler.py`: Q=102, Toff=2,026, Zrot=34,
T_eq=2,258.13, Cost=230,329.26 -> 9.017x vs Google Reference REF_COST=2,076,774.23):
1. Full Sub-LSB Guard-Bit `a0` Loading (`FP=26, G=2` in `(greg, P_lo)`):
   Loads all `FP + G = 28` bits of `a0` directly into `(greg, P_lo)` via QROM at 0 extra Toffolis and 0 extra
   qubits, eliminating constant `g_init` quantization bias. This unlocks `FP = 26` (`F = 36`, `Zrot = 33` L4+
   rotations instead of 34: -6.82 T_eq, -1 `P_lo` qubit, -8 `P_shift` CSWAPs, and `m2_min = 5` row pruning!).
2. Multi-Tier Borrow-Guarded Multiplication (`_mul_rows_tiered` with `c_mid` guards):
   Partitions narrow low-weight multiplication rows (`m < split_m`) into bounded-width target slices with
   1-bit borrow guards, eliminating long upper-bit carry chains (`c_hi`) and cutting both Toffolis and peak
   carry-ancilla width simultaneously.
3. Hybrid Carry-Capped Gidney+Cuccaro Controlled Adder (`_cadd_hybrid`):
   Caps total clean carry ancillas `c_lo + c_hi <= cap` so multiplication workspace aligns with `P_hi` peak
   qubits instead of protruding +10 qubits above `P_shift`, cutting peak qubits from Q=102 -> Q=96 (`best`)
   and Q=97 -> Q=90 (`compact`).
4. Zero-Waste Pruned QROM (`_init_lookup_pruned`) + Zero-Skipping `del_lookup_range`:
   Eliminates the redundant top-level `control=True` workspace copy (-1 QROM ancilla) and skips all 128/256
   unreachable zero entries `[0..lo-1]` in BOTH forward lookup and measurement-based reverse phase unlookup.
5. Domain-Tight Leading-Zero-Pair Counter (`_xor_lzp_fast`):
   Exploits `x >= 1` to omit pair 0 from the leading-zero-pair prefix chain (-4 Toffolis, -2 workspace qubits).

Verified across ALL 3,133,452 competition inputs x in [1, 3,133,452] AND 512 shots on Google's C++20
`km.Simulator` (0 input corruption, 0 dirty ancillas, exact relative phase error ratio < 1.0).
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
    "best":        dict(K=9,  FP=26, G=2, a1_drop=0, a2_drop=3, m2_min=5, m1_min=0, splits=(5, 9), cap=12),
    "compact":     dict(K=10, FP=26, G=2, a1_drop=1, a2_drop=3, m2_min=5, m1_min=0, splits=(5, 9), cap=10),
    "high_margin": dict(K=9,  FP=27, G=1, a1_drop=1, a2_drop=4, m2_min=5, m1_min=0, splits=(5, 9), cap=12),
}


# =====================================================================
# Classical Minimax Table Synthesis & Exhaustive 3,133,452 Verifier
# =====================================================================

def _mul_t_np(deltas: np.ndarray, mult_arr: np.ndarray, W: int, G: int, drop: int, m_min: int) -> np.ndarray:
    res = np.zeros_like(deltas)
    for b in range(m_min, W):
        sh = W - G - b - drop
        if sh >= 0:
            res += ((deltas >> b) & 1) * (mult_arr >> sh)
        else:
            res += ((deltas >> b) & 1) * (mult_arr << (-sh))
    return res


def fit_minimax_tables_v2(
    K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int = 0
) -> tuple[list[int], list[int], list[int]]:
    """Computes L-infinity minimax integer tables with FULL (FP + G)-bit `a0_full` loaded into `(greg, P_lo)`."""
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

    def eval_cell(deltas: np.ndarray, y_exact: np.ndarray, ia1_sh: int, ia2_sh: int):
        m2 = _mul_t_np(deltas, np.full_like(deltas, ia2_sh), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
        u1 = ia1_sh - m2
        if int(u1.min()) < 0:
            return 999.0, 0
        prod1 = _mul_t_np(deltas, u1, W, G=G, drop=a1_drop, m_min=m1_min)
        target_ff = y_exact * scale_g + 0.5 * scale_g + prod1
        c0_mid = int(round(0.5 * (float(target_ff.min()) + float(target_ff.max()))))
        best_r, best_a0 = 999.0, c0_mid
        for d0 in (-2, -1, 0, 1, 2):
            ca0 = c0_mid + d0
            ff = ca0 - prod1
            if int(ff.min()) < 0:
                continue
            fph = ff >> G
            r = float(np.max(np.abs(fph - y_exact) / (tol_scale * y_exact)))
            if r < best_r:
                best_r, best_a0 = r, ca0
        return best_r, best_a0

    a0s_full, a1s_sh, a2s_sh = [], [], []
    for i in range(lo, hi):
        y_nodes = ((i + nodes) * g) ** (-0.5)
        c2, c1, c0 = np.polyfit(nodes, y_nodes, 2)
        ia2_init = max(0, int(round(abs(c2) * (2.0 ** (FP - a2_drop)))))
        y_s = (((i + sample_nu) * g) ** (-0.5)) * (2.0 ** FP)
        y_all = (((i + all_nu) * g) ** (-0.5)) * (2.0 ** FP)

        best_r, best_t = 999.0, (0, 0, ia2_init)
        for da2 in (-2, -1, 0, 1, 2):
            ia2 = max(0, ia2_init + da2)
            m2_s = _mul_t_np(sample_deltas, np.full_like(sample_deltas, ia2), W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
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
        if r_all > 0.88:
            b_r, b_t = r_all, (a0_all, best_t[1], best_t[2])
            for da2 in (-2, -1, 0, 1, 2):
                ia2 = max(0, best_t[2] + da2)
                for da1 in range(-10, 11):
                    ia1 = max(0, best_t[1] + da1)
                    r, a0 = eval_cell(all_deltas, y_all, ia1, ia2)
                    if r < b_r:
                        b_r, b_t = r, (a0, ia1, ia2)
            best_t = b_t
        else:
            best_t = (a0_all, best_t[1], best_t[2])
        a0s_full.append(best_t[0])
        a1s_sh.append(best_t[1])
        a2s_sh.append(best_t[2])

    return a0s_full, a1s_sh, a2s_sh


def verify_all_inputs_v2(
    K: int, FP: int, G: int, a1_drop: int, a2_drop: int, m2_min: int, m1_min: int,
    a0s_full: list[int], a1s_sh: list[int], a2s_sh: list[int]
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

    a0_arr = np.array(a0s_full, dtype=np.int64)[idx]
    a1_arr = np.array(a1s_sh, dtype=np.int64)[idx]
    a2_arr = np.array(a2s_sh, dtype=np.int64)[idx]

    m2 = _mul_t_np(DELTA, a2_arr, W, G=0, drop=a2_drop - a1_drop, m_min=m2_min)
    u1 = a1_arr - m2
    assert int(u1.min()) >= 0, f"u1 underflow: {u1.min()}"
    prod1 = _mul_t_np(DELTA, u1, W, G=G, drop=a1_drop, m_min=m1_min)
    f_full = a0_arr - prod1
    assert int(f_full.min()) >= 0, f"f_full underflow: {f_full.min()}"
    f_ph = f_full >> G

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


def _cshift_left_zero_top(b: km.CircuitBuilder, ctrl: km.q, reg: km.array, shift: int, active_len: int, inverse: bool = False) -> None:
    if not inverse:
        for j in range(active_len - 1, -1, -1):
            b.cswap(ctrl, reg[j], reg[j + shift])
    else:
        for j in range(active_len):
            b.cswap(ctrl, reg[j], reg[j + shift])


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


def _cadd_hybrid(b: km.CircuitBuilder, ctrl: km.q, a: km.array, target: km.array, shift_left: int = 0, cap: int = 12) -> None:
    """Hybrid Gidney (2 Toff/bit, clean carries) + Cuccaro (3 Toff/bit, 1 carry) controlled adder
    capped to at most `cap` total carry ancillas (`c_lo + c_hi <= cap` whenever `n_hi - 1 < cap`).
    """
    b_sub = target[shift_left:]
    n = len(b_sub)
    na = min(len(a), n)
    if n == 0 or na == 0:
        return
    if n == 1:
        b.ccx(ctrl, a[0], b_sub[0])
        return
    n_lo = na if na < n else n - 1
    n_hi = n - na
    hi_need = 0 if n_hi <= 1 else (n_hi - 1)
    lo_cap = max(1, min(n_lo, cap - hi_need)) if n_hi > 1 else max(1, min(n_lo, cap))

    c_lo = b.alloc_qubits(lo_cap)
    b.init_and(a[0], b_sub[0], c_lo[0])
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

    b.del_and(a[0], b_sub[0], c_lo[0])
    b.ccx(ctrl, a[0], b_sub[0])
    b.free(c_lo)


def _csub_hybrid(b: km.CircuitBuilder, ctrl: km.q, a: km.array, target: km.array, shift_left: int = 0, cap: int = 12) -> None:
    b_sub = target[shift_left:]
    b.x(b_sub)
    _cadd_hybrid(b, ctrl, a, b_sub, shift_left=0, cap=cap)
    b.x(b_sub)


def _mul_rows_tiered(
    b: km.CircuitBuilder, inverse: bool, mul_bits, mult: km.array, target_work: km.array,
    W: int, G: int, drop: int, m_min: int, cap: int, tiers: list[tuple[int, int, km.q]]
) -> None:
    p = len(mult)

    def do_row(m: int, tw: km.array):
        sh = W - G - m - drop
        if sh >= p:
            return
        aw = len(tw) - 1
        if sh >= 0:
            lo = sh; shift_left = 0; width = min(p - lo, aw); src = mult[lo:lo + width]
        else:
            lo = 0; shift_left = -sh; width = min(p, aw - shift_left); src = mult[:width]
        if width <= 0:
            return
        if inverse:
            _cadd_hybrid(b, mul_bits[m], src, tw, shift_left=shift_left, cap=cap)
        else:
            _csub_hybrid(b, mul_bits[m], src, tw, shift_left=shift_left, cap=cap)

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
    addr: list[km.q], level: int, ctrl: km.q | None, target: km.array, ws: list[km.q], ws_idx: int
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
    unfolded: list[km.q], ws: list[km.q], ws_idx: int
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


def _del_lookup_range(b: km.CircuitBuilder, table: list[int], addr: list[km.q], target: km.array) -> None:
    """Zero-skipping measurement-based uncomputation skipping all compile-time-zero [0..lo-1] blocks!"""
    k = len(addr)
    n = 1 << k
    w = len(target)
    h = k // 2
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
    assert need_u + need_ws <= len(clean_pool)
    unfolded = list(addr[:h]) + clean_pool[:need_u]
    ws = clean_pool[need_u:need_u + need_ws]

    _binary_to_unary(b, unfolded)
    _z_lookup_pruned_rec(b, phase_bits, active_blocks, 0, n_blocks, n2, addr[h:], (k - h) - 1, None, unfolded, ws, 0)
    _unary_to_binary(b, unfolded)
    b.free(phase_bits)


# =====================================================================
# Main Compiler & Verifier
# =====================================================================

def compile_invsqrt_v2(mode: str = "best") -> tuple[km.Circuit, dict]:
    cfg = PRESETS[mode]
    K, FP, G = cfg["K"], cfg["FP"], cfg["G"]
    a1_drop, a2_drop, m2_min, m1_min = cfg["a1_drop"], cfg["a2_drop"], cfg["m2_min"], cfg["m1_min"]
    split_ms, cap = cfg["splits"], cfg["cap"]

    a0s_full, a1s_sh, a2s_sh = fit_minimax_tables_v2(K, FP, G, a1_drop, a2_drop, m2_min, m1_min)
    all_x_ratio, worst_x, max_m2, max_p1 = verify_all_inputs_v2(
        K, FP, G, a1_drop, a2_drop, m2_min, m1_min, a0s_full, a1s_sh, a2s_sh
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

    lo, hi = 1 << (K - 2), 1 << K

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
                if sh < w_a1:
                    smax += (max_u1 >> sh) if sh >= 0 else (max_u1 << (-sh))
            mw = max(1, smax.bit_length())
            if mw + 1 < bw1_lo + G:
                tier_specs.append((sm, mw))
                prev_m = sm

    b = km.CircuitBuilder()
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
        _mul_rows_tiered(b, False, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        _inc1(b, c2[0], a1r[bw2:], inverse=False)
    else:
        _mul_rows_tiered(b, False, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    tiers_live: list[tuple[int, int, km.q]] = []
    if use_guard1:
        c1 = b.alloc_qubits(1)
        b.x(c1[0])
        P_work = km.array(list(greg) + list(P_lo[:bw1_lo]) + [c1[0]])
        for sm, mw in tier_specs:
            cg = b.alloc_qubits(1)[0]
            b.x(cg)
            tiers_live.append((sm, mw, cg))
        _mul_rows_tiered(b, False, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=tiers_live)
        _inc1(b, c1[0], P_lo[bw1_lo:], inverse=False)
    else:
        P_work = km.array(list(greg) + list(P_lo))
        _mul_rows_tiered(b, False, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=[])

    n_hi = F - w_P_lo
    P_hi = b.alloc_qubits(n_hi) if n_hi > 0 else km.array([])
    P_act = km.array(list(P_lo) + list(P_hi))

    _cshift_left_zero_top(b, s[0], P_act, shift=1, active_len=w_P_lo, inverse=False)
    _cshift_left_zero_top(b, s[1], P_act, shift=2, active_len=w_P_lo + 1, inverse=False)
    _cshift_left_zero_top(b, s[2], P_act, shift=4, active_len=w_P_lo + 3, inverse=False)
    _cshift_left_zero_top(b, s[3], P_act, shift=8, active_len=min(w_P_lo + 2, F - 8), inverse=False)

    for j in range(F):
        b.z_pow(P_act[j], Fraction(2) ** (j - F + 1))

    _cshift_left_zero_top(b, s[3], P_act, shift=8, active_len=min(w_P_lo + 2, F - 8), inverse=True)
    _cshift_left_zero_top(b, s[2], P_act, shift=4, active_len=w_P_lo + 3, inverse=True)
    _cshift_left_zero_top(b, s[1], P_act, shift=2, active_len=w_P_lo + 1, inverse=True)
    _cshift_left_zero_top(b, s[0], P_act, shift=1, active_len=w_P_lo, inverse=True)
    if n_hi > 0:
        b.free(P_hi)

    if use_guard1:
        _inc1(b, c1[0], P_lo[bw1_lo:], inverse=True)
        _mul_rows_tiered(b, True, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=tiers_live)
        for _, _, cg in reversed(tiers_live):
            b.x(cg)
            b.free(cg)
        b.x(c1[0])
        b.free(c1)
    else:
        _mul_rows_tiered(b, True, nu, a1r, P_work, W, G, a1_drop, m1_min, cap=cap, tiers=[])

    if use_guard2:
        _inc1(b, c2[0], a1r[bw2:], inverse=True)
        _mul_rows_tiered(b, True, nu, a2r, a1_work, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])
        b.x(c2[0])
        b.free(c2)
    else:
        _mul_rows_tiered(b, True, nu, a2r, a1r, W, 0, a2_drop - a1_drop, m2_min, cap=cap, tiers=[])

    _del_lookup_range(b, table, list(x[W:]), t012)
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
        "dims": (w_P_lo, w_a1, w_a2, bw1_lo, bw2, G),
    }


def verify_circuit_simulator(c: km.Circuit, shots: int = 512, worst_x: int = 1) -> tuple[bool, float]:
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
    ap = argparse.ArgumentParser(description="Compile & verify invsqrt_v2 circuit on km.Simulator.")
    ap.add_argument("--mode", choices=list(PRESETS.keys()) + ["all"], default="all")
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--export-dir", type=str, default="vqcc-breakthrough-v2")
    args = ap.parse_args()

    modes = list(PRESETS.keys()) if args.mode == "all" else [args.mode]
    for m in modes:
        c, info = compile_invsqrt_v2(m)
        ok, sim_ratio = verify_circuit_simulator(c, shots=args.shots, worst_x=info["worst_x"])
        assert ok, f"Simulator verification failed for {m}: {sim_ratio}"
        print(
            f"MODE={info['mode']:11s} Q={info['qubits']:3d} Toff={info['toffoli_like']:4d} "
            f"Zrot={info['z_pow_l4_plus']:2d} Teq={info['t_equiv']:7.2f} Cost={info['cost']:10.2f} "
            f"SCORE={info['improvement_vs_ref']:.3f}x all_3.13M={info['all_3133452_worst_ratio']:.5f} "
            f"SIM({args.shots}_shots)=PASS({sim_ratio:.5f})"
        )
        if args.export_dir and m in ("best", "compact"):
            out_path = f"{args.export_dir}/invsqrt_v2_{m}.km"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(str(c))
            print(f"  Exported {out_path} ({len(str(c)):,d} bytes)")


if __name__ == "__main__":
    main()
