"""dqi_chien_forney_tower.py: Modular 0-Toffoli Linear Tower-Field GF((2^3)^4) Chien Search +
138-Toffoli Tower Forney Error Evaluator + End-to-End Reversible RS(4095, 4025) Decoder Wrapper
for Google Quantum AI VQCC Benchmark II (`dqi`).

Key breakthroughs:
1. 0-Toffoli Linear Tower Polynomial Evaluation (`ixor_poly_tower_at`):
   Evaluates Lambda(alpha^{-p}), formal derivative Lambda'(alpha^{-p}), and Omega(alpha^{-p})
   (or shifted riBM Omega_hat(alpha^{-p}) * alpha^{-2tp}!) at any fixed position p in [0, 4094]
   using pure CNOT networks (0 Toffolis, 0 ancillas).
2. 203-Toffoli Reversible Tower Forney Error Value Evaluator (`forney_eval_pos_tower`):
   Reuses `compute_tower_inv_138` (138 Toffolis fwd, 0 rev, safe even when Lambda'(alpha^{-p}) == 0
   via 0^4094 = 0!), 42-Toffoli Toom-4 multiplication + 0-Toffoli HMR uncomputation, 12-Toffoli
   controlled output XOR, and 11-Toffoli compute+HMR-uncompute zero-detection (`is_err = (Lambda == 0)`):
   EXACTLY 203 Toffolis per position, ZERO Z_POW / T gates, 0 dirty ancillas!
3. End-to-End Reversible DQI Decoder Slice (`build_end_to_end_rs4095_decoder_slice`):
   Snaps `forney_eval_pos_tower(shifted_omega=True)` directly onto the midpoint of
   `build_sibm_v4_inplace_core` (0 output copy registers for Omega/Lambda!), recovering exact
   standard-basis GF(2^12) error values E_k at any subset of code positions (including both error
   and non-error positions) and cleanly uncomputing SiBM to restore S[0..29] untouched!
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
import kickmix as km

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dqi_gf2_tower import (
    GF12_POLY,
    apply_basis_std_to_tower,
    apply_basis_tower_to_std,
    gf12_tower_mul,
    ixor_gf12_tower_mul,
    std_to_tower,
    tower_to_std,
    uncompute_gf12_tower_sum,
)
from dqi_ribm_v4 import (
    build_sibm_v4_inplace_core,
    classical_sibm_std,
    compute_tower_inv_138,
    gf_inv_fast,
    gf_mul_fast,
    gf_tables,
    uncompute_tower_inv_138,
)


# =====================================================================
# Classical Precomputation: 0-Toffoli Linear CNOT Maps in GF((2^3)^4)
# =====================================================================

_EXP12, _LOG12 = gf_tables(GF12_POLY, 12)
_N_RS = 4095
_CONST_CNOT_CACHE: dict[int, list[tuple[int, int]]] = {}


def _const_tower_mul_cnots(c_tower: int) -> list[tuple[int, int]]:
    """Returns exact GF(2) CNOT list for `dst ^= c_tower *_tower src` (0 Toffolis!)."""
    cached = _CONST_CNOT_CACHE.get(c_tower)
    if cached is not None:
        return cached
    pairs: list[tuple[int, int]] = []
    if c_tower != 0:
        for i in range(12):
            col = gf12_tower_mul(c_tower, 1 << i)
            for out_b in range(12):
                if (col >> out_b) & 1:
                    pairs.append((i, out_b))
    _CONST_CNOT_CACHE[c_tower] = pairs
    return pairs


def ixor_const_tower_mul(b: km.CircuitBuilder, c_tower: int, src: km.array, dst: km.array) -> None:
    """Applies `dst ^= c_tower *_tower src` using pure CNOTs (0 Toffolis, 0 ancillas)."""
    if c_tower == 0:
        return
    if c_tower == 1:
        for q1, q2 in zip(src, dst):
            b.cx(q1, q2)
        return
    for s_bit, d_bit in _const_tower_mul_cnots(c_tower):
        b.cx(src[s_bit], dst[d_bit])


def ixor_poly_tower_at(b: km.CircuitBuilder, poly_regs: list[km.array], x_tower: int, dst: km.array, scale_tower: int = 1) -> None:
    """Applies `dst ^= scale_tower * sum_j (x_tower^j) * poly_regs[j]` (0 Toffolis, 0 ancillas!)."""
    cur = scale_tower
    for reg in poly_regs:
        ixor_const_tower_mul(b, cur, reg, dst)
        cur = gf12_tower_mul(cur, x_tower)


def ixor_deriv_tower_at(b: km.CircuitBuilder, poly_regs: list[km.array], x_tower: int, dst: km.array) -> None:
    """Applies `dst ^= P'(x_tower) = sum_{j odd} (x_tower^{j-1}) * poly_regs[j]` in char 2 (0 Toffolis!)."""
    x2 = gf12_tower_mul(x_tower, x_tower)
    cur = 1
    for j in range(1, len(poly_regs), 2):
        ixor_const_tower_mul(b, cur, poly_regs[j], dst)
        cur = gf12_tower_mul(cur, x2)


# =====================================================================
# 11-Toffoli Zero Detector with 0-Toffoli HMR Uncomputation
# =====================================================================

def _compute_is_zero_12(b: km.CircuitBuilder, reg: km.array) -> tuple[km.q, list[km.q]]:
    """Computes `flag = (reg == 0)` for a 12-qubit register using `init_and` tree:
    EXACTLY 11 Toffolis forward, 0 Toffolis backward via `_uncompute_is_zero_12`!
    """
    assert len(reg) == 12
    b.x(reg)
    anc = list(b.alloc_qubits(11))
    b.init_and(reg[0], reg[1], anc[0])
    for i in range(2, 12):
        b.init_and(anc[i - 2], reg[i], anc[i - 1])
    b.x(reg)
    return anc[-1], anc


def _uncompute_is_zero_12(b: km.CircuitBuilder, reg: km.array, anc: list[km.q]) -> None:
    """Zero-Toffoli `del_and` uncomputation of `_compute_is_zero_12`!"""
    b.x(reg)
    for i in range(11, 1, -1):
        b.del_and(anc[i - 2], reg[i], anc[i - 1])
    b.del_and(reg[0], reg[1], anc[0])
    b.x(reg)
    b.free(anc)


# =====================================================================
# 203-Toffoli Modular Tower Chien Search + Forney Error Evaluator
# =====================================================================

def forney_eval_pos_tower(
    b: km.CircuitBuilder,
    om_regs: list[km.array],
    lam_regs: list[km.array],
    pos: int,
    err_out_tower: km.array,
    shifted_omega: bool = False,
    t: int = 15,
) -> None:
    """Reversibly XORs the exact RS(4095, 4025) error value at code position `pos in [0, 4094]`
    into `err_out_tower` (12 qubits in tower basis), controlled on `Lambda(alpha^{-pos}) == 0`!
    - If `shifted_omega=False`: uses standard `Omega(x) = S(x) * Lambda(x) mod x^t`:
        `e_pos = Omega(alpha^{-pos}) / Lambda'(alpha^{-pos})`
    - If `shifted_omega=True`: uses riBM's shifted `Omega_hat(x) = delta_{2t}[0..t-1]`, exploiting
      the exact key-equation identity `Omega(x_p) = x_p^{2t} * Omega_hat(x_p)` at every root of `Lambda`
      (folding `alpha^{-2t*pos}` directly into the 0-Toffoli linear evaluation!).
    Total cost: 11 (is_zero) + 138 (tower inv) + 42 (Toom-4 mul) + 12 (controlled XOR) = 203 Toffolis!
    Zero Z_POW / T gates, 0 dirty ancillas, safe even when Lambda'(alpha^{-pos}) == 0!
    """
    x_inv_std = _EXP12[(_N_RS - pos) % _N_RS]
    x_inv_tower = std_to_tower(x_inv_std)
    if shifted_omega:
        om_scale_std = _EXP12[(_N_RS - ((2 * t * pos) % _N_RS)) % _N_RS]
        om_scale_tower = std_to_tower(om_scale_std)
    else:
        om_scale_tower = 1

    # 1. Chien search: chi = Lambda(alpha^{-pos}) (0 Toffolis) -> is_err = (chi == 0) (11 Toffolis fwd, 0 rev!)
    chi = b.alloc_qubits(12)
    ixor_poly_tower_at(b, lam_regs, x_inv_tower, chi)
    is_err, zero_anc = _compute_is_zero_12(b, chi)

    # 2. Formal derivative: lp = Lambda'(alpha^{-pos}) (0 Toffolis) -> lp_inv = lp^4094 (138 Toffolis fwd, 0 rev!)
    lp = b.alloc_qubits(12)
    ixor_deriv_tower_at(b, lam_regs, x_inv_tower, lp)
    lp_inv, inv_scaf = compute_tower_inv_138(b, lp)

    # 3. Error evaluator: om_val = (scale) * Omega(alpha^{-pos}) (0 Toffolis)
    om_val = b.alloc_qubits(12)
    ixor_poly_tower_at(b, om_regs, x_inv_tower, om_val, scale_tower=om_scale_tower)

    # 4. Product ev = om_val * lp_inv (42 Toffolis fwd, 0 rev!) & controlled XOR into err_out (12 Toffolis!)
    ev = b.alloc_qubits(12)
    ixor_gf12_tower_mul(b, om_val, lp_inv, ev)
    for bit_i in range(12):
        b.ccx(is_err, ev[bit_i], err_out_tower[bit_i])

    # 5. Exact 0-Toffoli reverse uncomputation of ev, om_val, lp_inv, lp, is_err, chi!
    uncompute_gf12_tower_sum(b, ev, [(om_val, lp_inv)])
    b.free(ev)

    ixor_poly_tower_at(b, om_regs, x_inv_tower, om_val, scale_tower=om_scale_tower)
    b.free(om_val)

    uncompute_tower_inv_138(b, lp, lp_inv, inv_scaf)
    ixor_deriv_tower_at(b, lam_regs, x_inv_tower, lp)
    b.free(lp)

    _uncompute_is_zero_12(b, chi, zero_anc)
    ixor_poly_tower_at(b, lam_regs, x_inv_tower, chi)
    b.free(chi)


# =====================================================================
# Standalone Position Circuit & End-to-End RS(4095, 4025) Decoder Slice
# =====================================================================

def build_standalone_forney_pos(pos: int, t: int = 15, shifted_omega: bool = False) -> km.Circuit:
    """Builds a standalone circuit taking `(Om0..Om{t-1}, La0..La{t})` in standard GF(2^12) basis
    and writing the recovered error value at `pos` into `E` (standard GF(2^12) basis).
    """
    b = km.CircuitBuilder()
    Om = [b.create_quantum_register(12, name=f"Om{j}") for j in range(t)]
    La = [b.create_quantum_register(12, name=f"La{j}") for j in range(t + 1)]
    E = b.create_quantum_register(12, name="E")

    for reg in Om:
        apply_basis_std_to_tower(b, reg)
    for reg in La:
        apply_basis_std_to_tower(b, reg)

    forney_eval_pos_tower(b, Om, La, pos=pos, err_out_tower=E, shifted_omega=shifted_omega, t=t)

    apply_basis_tower_to_std(b, E)
    for reg in La:
        apply_basis_tower_to_std(b, reg)
    for reg in Om:
        apply_basis_tower_to_std(b, reg)
    return b.finish_circuit()


def build_end_to_end_rs4095_decoder_slice(positions: list[int], t: int = 15) -> km.Circuit:
    """Full end-to-end reversible RS(4095, 4025) decoder slice:
      Input:  `S0..S29` (standard GF(2^12) syndromes, restored 100% untouched!)
      Output: `E0..E{k-1}` (standard GF(2^12) recovered error magnitudes at `positions`!)
    Uses `build_sibm_v4_inplace_core` (zero Omega/Lambda copy registers!) + 203-Toffoli
    `forney_eval_pos_tower(shifted_omega=True)` at the midpoint!
    """
    E_regs: list[km.array] = []

    def midpoint_chien_forney(b: km.CircuitBuilder, om_hat: list[km.array], lam: list[km.array]):
        for idx, pos in enumerate(positions):
            e_reg = b.create_quantum_register(12, name=f"E{idx}")
            E_regs.append(e_reg)
            forney_eval_pos_tower(b, om_hat, lam, pos=pos, err_out_tower=e_reg, shifted_omega=True, t=t)
            apply_basis_tower_to_std(b, e_reg)

    return build_sibm_v4_inplace_core(t=t, midpoint_fn=midpoint_chien_forney)


# =====================================================================
# Classical (200 vectors) + Quantum km.Simulator Verification Suite
# =====================================================================

def _classical_ribm_omega_hat(syns: list[int], t: int) -> tuple[list[int], list[int]]:
    two_t = 2 * t
    L = 3 * t + 1
    delta = [0] * L
    theta = [0] * L
    for i in range(two_t):
        delta[i] = syns[i]
        theta[i] = syns[i]
    delta[3 * t] = 1
    theta[3 * t] = 1
    gamma, kv = 1, 0
    for _r in range(two_t):
        d0 = delta[0]
        dn = [0] * L
        for i in range(L):
            dh = delta[i + 1] if i + 1 < L else 0
            dn[i] = gf_mul_fast(gamma, dh, _EXP12, _LOG12) ^ gf_mul_fast(d0, theta[i], _EXP12, _LOG12)
        if d0 != 0 and kv >= 0:
            theta = [delta[i + 1] if i + 1 < L else 0 for i in range(L)]
            gamma = d0
            kv = -kv - 1
        else:
            kv += 1
        delta = dn
    return delta[:t], delta[t:2 * t + 1]


def verify_classical_chien_forney_tower(trials: int = 200, t: int = 15) -> None:
    """Verifies BOTH standard Omega and shifted riBM Omega_hat Chien + Forney in tower basis
    across 200 RS(4095, 4025) error vectors (0..15 errors), testing ALL error positions plus random
    non-error positions on every codeword!
    """
    rng = random.Random(20270101)
    for trial in range(trials):
        num_err = trial % (t + 1)
        positions = sorted(rng.sample(range(_N_RS), num_err))
        err_map = {p: rng.randint(1, _N_RS) for p in positions}
        syns = []
        for j in range(1, 2 * t + 1):
            s = 0
            for p, ev in err_map.items():
                s ^= gf_mul_fast(ev, _EXP12[(j * p) % _N_RS], _EXP12, _LOG12)
            syns.append(s)
        om_std, lam_std = classical_sibm_std(syns, t, _EXP12, _LOG12)
        om_hat_std, lam_hat_std = _classical_ribm_omega_hat(syns, t)
        assert lam_std == lam_hat_std

        om_t = [std_to_tower(v) for v in om_std]
        om_hat_t = [std_to_tower(v) for v in om_hat_std]
        lam_t = [std_to_tower(v) for v in lam_std]

        # Test all true error positions + 5 random non-error positions
        non_errs = []
        while len(non_errs) < 5:
            cand = rng.randrange(_N_RS)
            if cand not in err_map:
                non_errs.append(cand)

        for pos in positions + non_errs:
            x_inv = std_to_tower(_EXP12[(_N_RS - pos) % _N_RS])
            # Evaluate Lambda(x_inv) in tower
            chi = 0
            xp = 1
            for c in lam_t:
                chi ^= gf12_tower_mul(c, xp)
                xp = gf12_tower_mul(xp, x_inv)
            if pos not in err_map:
                assert chi != 0, f"False Chien root at non-error pos {pos} on trial {trial}"
                continue
            assert chi == 0, f"Missed Chien root at error pos {pos} on trial {trial}"
            # Formal derivative in tower
            lp = 0
            x2 = gf12_tower_mul(x_inv, x_inv)
            xp2 = 1
            for j in range(1, len(lam_t), 2):
                lp ^= gf12_tower_mul(lam_t[j], xp2)
                xp2 = gf12_tower_mul(xp2, x2)
            assert lp != 0
            lp_inv = std_to_tower(gf_inv_fast(tower_to_std(lp), _EXP12, _LOG12, _N_RS))

            # Standard Omega
            ov = 0
            xp = 1
            for c in om_t:
                ov ^= gf12_tower_mul(c, xp)
                xp = gf12_tower_mul(xp, x_inv)
            got_std = tower_to_std(gf12_tower_mul(ov, lp_inv))
            assert got_std == err_map[pos], f"Standard Forney mismatch trial {trial} pos {pos}"

            # Shifted riBM Omega_hat * x_inv^{2t}
            ohv = 0
            xp = std_to_tower(_EXP12[(_N_RS - ((2 * t * pos) % _N_RS)) % _N_RS])
            for c in om_hat_t:
                ohv ^= gf12_tower_mul(c, xp)
                xp = gf12_tower_mul(xp, x_inv)
            got_hat = tower_to_std(gf12_tower_mul(ohv, lp_inv))
            assert got_hat == err_map[pos], f"Shifted Omega_hat Forney mismatch trial {trial} pos {pos}"


def verify_standalone_forney_simulator(pos: int = 1337, t: int = 15, shots: int = 32) -> dict:
    """Verifies standalone 203-Toffoli Tower Chien+Forney circuit on km.Simulator across:
    - True error shots (pos in error set, recovering exact GF(2^12) error magnitude),
    - Non-error shots (pos not in error set, returning 0),
    - Corner shots with `Lambda'(alpha^{-pos}) == 0` (confirming 0-division safety in superposition!).
    """
    c = build_standalone_forney_pos(pos=pos, t=t, shifted_omega=False)
    st = c.operation_statistics()
    toff = st.num_toffoli_like
    zrot = st.num_z_pow(min_clifford_hierarchy_level=3)
    assert toff == 203, f"Expected exact 203 Toffolis, got {toff}"
    assert zrot == 0, f"Expected 0 Z_POW/T gates, got {zrot}"

    rng = random.Random(20270101)
    cases = []
    for k in range(shots):
        if k == 0:
            # Corner case: 0 errors -> Lambda(x) = 1 -> Lambda'(x) == 0 everywhere!
            emap = {}
        elif k == 1:
            # Corner case: 2 errors with Lambda = 1 + c2*x^2 (Lambda'(x) == 0 identically!)
            # Actually just test a random non-error + explicit synthetic Lam=[1,0,1,0...] below
            emap = {}
        elif k % 2 == 0:
            # Force `pos` to be an error position!
            num_extra = (k // 2) % t
            others = [p for p in rng.sample(range(_N_RS), num_extra + 1) if p != pos][:num_extra]
            ps = sorted([pos] + others)
            emap = {p: rng.randint(1, _N_RS) for p in ps}
        else:
            # Force `pos` to be a non-error position!
            num_err = (k // 2) % t + 1
            ps = []
            while len(ps) < num_err:
                cand = rng.randrange(_N_RS)
                if cand != pos and cand not in ps:
                    ps.append(cand)
            emap = {p: rng.randint(1, _N_RS) for p in sorted(ps)}

        syns = []
        for j in range(1, 2 * t + 1):
            s = 0
            for p, ev in emap.items():
                s ^= gf_mul_fast(ev, _EXP12[(j * p) % _N_RS], _EXP12, _LOG12)
            syns.append(s)
        om, lam = classical_sibm_std(syns, t, _EXP12, _LOG12)
        exp_e = emap.get(pos, 0)
        if k == 1:
            # Synthetic non-root with Lambda'(x) == 0 identically (all odd coeffs 0!)
            lam = [1, 0, 5, 0] + [0] * (t - 3)
            om = [7] + [0] * (t - 1)
            exp_e = 0
        cases.append((om, lam, exp_e))

    sim = km.Simulator(batch_size=shots)
    sim.use_same_registers_as(c)
    for shot, (om, lam, _) in enumerate(cases):
        for j in range(t):
            sim.write_within_shot(f"Om{j}", shot, om[j])
        for j in range(t + 1):
            sim.write_within_shot(f"La{j}", shot, lam[j])
        sim.write_within_shot("E", shot, 0)
    sim.do(c)

    io_q = (t + (t + 1) + 1) * 12
    for shot, (om, lam, exp_e) in enumerate(cases):
        for j in range(t):
            assert sim.read_within_shot(f"Om{j}", shot, out=int) == om[j]
        for j in range(t + 1):
            assert sim.read_within_shot(f"La{j}", shot, out=int) == lam[j]
        got_e = sim.read_within_shot("E", shot, out=int)
        assert got_e == exp_e, f"Shot {shot}: got E={got_e} != expected {exp_e}"
        for qi in range(io_q, c.num_qubits):
            assert sim.read_within_shot(km.q(qi), shot, out=int) == 0
        assert abs(float(sim.read_shot_phase(shot)) % 2.0) < 1e-9

    return {
        "pos": pos,
        "qubits": c.num_qubits,
        "ancillas": c.num_qubits - io_q,
        "toffoli_like": toff,
        "z_pow_l3_plus": zrot,
        "shots_passed": shots,
    }


def verify_end_to_end_slice_simulator(positions: list[int] | None = None, t: int = 15, shots: int = 16) -> dict:
    """Verifies full End-to-End Reversible RS(4095, 4025) Decoder Slice on km.Simulator:
    S[0..29] -> In-Place SiBM v4 -> Tower Chien+Forney(shifted_omega=True) -> E[0..k-1] -> Uncompute SiBM!
    """
    if positions is None:
        positions = [0, 42, 1337, 4094]
    c = build_end_to_end_rs4095_decoder_slice(positions=positions, t=t)
    st = c.operation_statistics()
    toff = st.num_toffoli_like
    zrot = st.num_z_pow(min_clifford_hierarchy_level=3)
    assert zrot == 0, f"Expected 0 Z_POW/T gates, got {zrot}"

    rng = random.Random(20270101)
    cases = []
    for k in range(shots):
        # Mix hits on `positions` + extra random error positions (total weight 0..15)!
        emap = {}
        if k > 0:
            hit_subset = [p for idx, p in enumerate(positions) if ((k >> idx) & 1)]
            for p in hit_subset:
                emap[p] = rng.randint(1, _N_RS)
            extra_n = min(t - len(emap), k % (t + 1))
            while len(emap) < len(hit_subset) + extra_n:
                cand = rng.randrange(_N_RS)
                if cand not in emap and cand not in positions:
                    emap[cand] = rng.randint(1, _N_RS)
        syns = []
        for j in range(1, 2 * t + 1):
            s = 0
            for p, ev in emap.items():
                s ^= gf_mul_fast(ev, _EXP12[(j * p) % _N_RS], _EXP12, _LOG12)
            syns.append(s)
        cases.append((syns, emap))

    sim = km.Simulator(batch_size=shots)
    sim.use_same_registers_as(c)
    for shot, (syns, _) in enumerate(cases):
        for j in range(2 * t):
            sim.write_within_shot(f"S{j}", shot, syns[j])
        for idx in range(len(positions)):
            sim.write_within_shot(f"E{idx}", shot, 0)
    sim.do(c)

    io_names = {f"S{j}" for j in range(2 * t)} | {f"E{idx}" for idx in range(len(positions))}
    io_qs = set()
    for name in io_names:
        for q in c.register_data[name]:
            io_qs.add(q)

    for shot, (syns, emap) in enumerate(cases):
        for j in range(2 * t):
            assert sim.read_within_shot(f"S{j}", shot, out=int) == syns[j], f"S{j} corrupted shot {shot}"
        for idx, pos in enumerate(positions):
            got_e = sim.read_within_shot(f"E{idx}", shot, out=int)
            exp_e = emap.get(pos, 0)
            assert got_e == exp_e, f"Shot {shot} pos {pos}: got E{idx}={got_e} != {exp_e}"
        for qi in range(c.num_qubits):
            q_obj = km.q(qi)
            if q_obj not in io_qs:
                assert sim.read_within_shot(q_obj, shot, out=int) == 0, f"Dirty ancilla q{qi} shot {shot}"
        assert abs(float(sim.read_shot_phase(shot)) % 2.0) < 1e-9, f"Phase error shot {shot}"

    return {
        "positions": positions,
        "qubits": c.num_qubits,
        "toffoli_like": toff,
        "z_pow_l3_plus": zrot,
        "cost_qt": c.num_qubits * toff,
        "cost_q2t": c.num_qubits * c.num_qubits * toff,
        "shots_passed": shots,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify Tower-Field Chien Search + Forney Error Evaluator on km.Simulator.")
    ap.add_argument("--shots", type=int, default=32)
    args = ap.parse_args()

    print("1. Classical RS(4095, 4025) Tower Chien + Forney verification (200 vectors, standard & shifted Omega):")
    verify_classical_chien_forney_tower(200, t=15)
    print("   PASS: 200/200 classical vectors (error + non-error positions) 100% exact!\n")

    print("2. Standalone 203-Toffoli Tower Chien+Forney position module on km.Simulator:")
    sf = verify_standalone_forney_simulator(pos=1337, t=15, shots=args.shots)
    print(
        f"   PASS: pos={sf['pos']} Q={sf['qubits']} (ancillas={sf['ancillas']}) Toff={sf['toffoli_like']} "
        f"Zrot={sf['z_pow_l3_plus']} | {sf['shots_passed']}/{sf['shots_passed']} exact (incl. Lambda'=0 corner)!\n"
    )

    print("3. Full End-to-End Reversible RS(4095, 4025) Decoder Slice (S -> In-Place SiBM v4 -> Chien+Forney -> E -> Uncompute):")
    e2e = verify_end_to_end_slice_simulator(positions=[0, 42, 1337, 4094], t=15, shots=min(16, args.shots))
    print(
        f"   PASS: positions={e2e['positions']} Q={e2e['qubits']:,d} Toff={e2e['toffoli_like']:,d} "
        f"Zrot={e2e['z_pow_l3_plus']} Q*T={e2e['cost_qt']:,d} Q^2*T={e2e['cost_q2t']:,d} | "
        f"{e2e['shots_passed']}/{e2e['shots_passed']} exact!"
    )


if __name__ == "__main__":
    main()
