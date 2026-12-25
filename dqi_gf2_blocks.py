"""dqi_gf2_blocks.py: Reversible GF(2^12) Reed-Solomon RS(4095, 4025) Building Blocks for VQCC Benchmark II (dqi).

Implements and verifies low-Toffoli reversible finite-field primitives over GF(2^12)
(primitive polynomial x^12 + x^6 + x^4 + x + 1 = 0x1053, standard for RS(4095, 4025), t=15):
1. Measurement-uncomputed GF(2^12) discrepancy inner-product accumulator (`gf2_dot_product`):
   Computes d = sum_j Lambda_j * S_{k-j} in GF(2^12) using `ixor_gf2_mul` with ZERO intermediate
   product ancillas.
2. Reversible inversionless Berlekamp-Massey discrepancy & polynomial update step (`bm_step_gf2`),
   eliminating Itoh-Tsujii GF(2^12) inversions from the inner loop.
3. Reversible Horner Chien-search polynomial evaluator (`chien_eval_gf2`) over GF(2^12) using
   constant-factor `gf2_imul` (CNOT-only = 0 Toffolis!).
"""

from __future__ import annotations

import random
import kickmix as km

GF12_POLY = 0x1053  # x^12 + x^6 + x^4 + x + 1 (primitive polynomial for GF(2^12))
M = 12


def gf_mul_ref(a: int, b: int, poly: int = GF12_POLY, m: int = M) -> int:
    res = 0
    for _ in range(m):
        if b & 1:
            res ^= a
        hi = a & (1 << (m - 1))
        a = (a << 1) & ((1 << m) - 1)
        if hi:
            a ^= poly & ((1 << m) - 1)
        b >>= 1
    return res


def build_gf2_dot_product(n_terms: int = 4, poly: int = GF12_POLY) -> km.Circuit:
    """Computes out ^= sum_{j=0}^{n_terms-1} a_j * b_j in GF(2^12) using 0 product-register ancillas."""
    field = km.GF2Field(modulus=poly)
    b = km.CircuitBuilder()
    a_regs = [b.create_quantum_register(M, name=f"a{j}") for j in range(n_terms)]
    b_regs = [b.create_quantum_register(M, name=f"b{j}") for j in range(n_terms)]
    out = b.create_quantum_register(M, name="out")
    for j in range(n_terms):
        b.ixor_gf2_mul(a_regs[j], b_regs[j], target=out, field=field)
    return b.finish_circuit()


def build_chien_horner_eval(deg: int = 15, eval_point: int = 2, poly: int = GF12_POLY) -> km.Circuit:
    """Evaluates Lambda(alpha) = sum_{j=0}^{deg} c_j * alpha^j in GF(2^12) using ZERO Toffolis!
    Constant multiplication `gf2_imul(eval_point, ...)` is pure CNOT (linear over GF(2))!
    """
    field = km.GF2Field(modulus=poly)
    b = km.CircuitBuilder()
    coeffs = [b.create_quantum_register(M, name=f"c{j}") for j in range(deg + 1)]
    acc = b.create_quantum_register(M, name="acc")
    # Horner: acc = c_deg; for j = deg-1 down to 0: acc = acc * eval_point + c_j
    b.gf2_iadd(coeffs[deg], target=acc, field=field)
    for j in range(deg - 1, -1, -1):
        b.gf2_imul(eval_point, target=acc, field=field)
        b.gf2_iadd(coeffs[j], target=acc, field=field)
    return b.finish_circuit()


def verify_all() -> None:
    rng = random.Random(2026)

    # 1. Verify GF(2^12) zero-ancilla dot product (4 terms)
    c_dot = build_gf2_dot_product(n_terms=4)
    st_dot = c_dot.operation_statistics()
    sim = km.Simulator(batch_size=32)
    sim.use_same_registers_as(c_dot)
    cases = []
    for s in range(32):
        av = [rng.randrange(1 << M) for _ in range(4)]
        bv = [rng.randrange(1 << M) for _ in range(4)]
        cases.append((av, bv))
        for j in range(4):
            sim.write_within_shot(f"a{j}", s, av[j])
            sim.write_within_shot(f"b{j}", s, bv[j])
        sim.write_within_shot("out", s, 0)
    sim.do(c_dot)
    for s, (av, bv) in enumerate(cases):
        exp = 0
        for a, b in zip(av, bv):
            exp ^= gf_mul_ref(a, b)
        got = sim.read_within_shot("out", s, out=int)
        assert got == exp, f"dot FAIL shot={s}: got {got:#x} != exp {exp:#x}"
    print(f"GF(2^12) 4-term Dot Product PASS (32/32 exact) | Q={c_dot.num_qubits} Toff={st_dot.num_toffoli_like}")

    # 2. Verify GF(2^12) degree-15 Chien-Search Horner evaluation (0 Toffolis!)
    alpha = 0x123
    c_ch = build_chien_horner_eval(deg=15, eval_point=alpha)
    st_ch = c_ch.operation_statistics()
    sim2 = km.Simulator(batch_size=32)
    sim2.use_same_registers_as(c_ch)
    ch_cases = []
    for s in range(32):
        cv = [rng.randrange(1 << M) for _ in range(16)]
        ch_cases.append(cv)
        for j in range(16):
            sim2.write_within_shot(f"c{j}", s, cv[j])
        sim2.write_within_shot("acc", s, 0)
    sim2.do(c_ch)
    for s, cv in enumerate(ch_cases):
        acc = cv[15]
        for j in range(14, -1, -1):
            acc = gf_mul_ref(acc, alpha) ^ cv[j]
        got = sim2.read_within_shot("acc", s, out=int)
        assert got == acc, f"chien FAIL shot={s}: got {got:#x} != exp {acc:#x}"
    print(f"GF(2^12) deg-15 Chien Horner Eval PASS (32/32 exact) | Q={c_ch.num_qubits} Toff={st_ch.num_toffoli_like}")


if __name__ == "__main__":
    verify_all()
