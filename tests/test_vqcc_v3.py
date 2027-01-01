"""Comprehensive pytest suite for Google Quantum AI VQCC Enter-to-Win Push #2 (vqcc-push2-v3)."""

from __future__ import annotations

import sys
from pathlib import Path
import kickmix as km

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import invsqrt_v3 as inv3
import dqi_gf2_tower as dqi_t
import dqi_ribm_v4 as dqi4
import dqi_chien_forney_tower as dqi_cf


def test_invsqrt_v3_best_all3M_kmb_and_1024_shots():
    c, info = inv3.compile_invsqrt_v3("best")
    assert info["qubits"] <= 94
    assert info["cost"] < 212_381.76, "Must strictly beat invsqrt_v2 best cost"
    assert info["improvement_vs_ref"] > 10.0, "Must exceed 10.0x vs Google Ref"
    assert info["all_3133452_worst_ratio"] < 0.98
    assert info["registers"] == ["x"]

    kmb_path = ROOT / "invsqrt_v3_best.kmb"
    c_reloaded = inv3.export_kmb_and_verify_schema(c, kmb_path)
    assert list(c_reloaded.register_data.keys()) == ["x"]
    assert len(c_reloaded.register_data["x"]) == 22

    ok, sim_ratio = inv3.verify_circuit_simulator(c_reloaded, shots=1024, worst_x=info["worst_x"])
    assert ok and sim_ratio < 1.0


def test_invsqrt_v3_compact63_q63_kmb_and_1024_shots():
    c, info = inv3.compile_invsqrt_v3("compact63")
    assert info["qubits"] == 63, f"Expected exact Q=63, got {info['qubits']}"
    assert info["all_3133452_worst_ratio"] < 1.0
    assert info["registers"] == ["x"]

    kmb_path = ROOT / "invsqrt_v3_compact63.kmb"
    c_reloaded = inv3.export_kmb_and_verify_schema(c, kmb_path)
    assert c_reloaded.num_qubits == 63
    assert list(c_reloaded.register_data.keys()) == ["x"]

    ok, sim_ratio = inv3.verify_circuit_simulator(c_reloaded, shots=1024, worst_x=info["worst_x"])
    assert ok and sim_ratio < 1.0


def test_dqi_tower_primitives_and_138_inv():
    dqi_t.verify_isomorphism(2000)
    prim = dqi_t.verify_quantum_primitives(32)
    assert prim["tower_mul_toff"] == 42
    inv_info = dqi4.verify_tower_inv_138_simulator(64)
    assert inv_info["toffoli_like"] == 138
    assert inv_info["ancillas"] <= 45


def test_dqi_ribm_v4_classical_and_simulator():
    dqi4.verify_classical_rs4095(200)

    c_full = dqi4.build_sibm_v4(t=15, include_omega=True)
    res_full = dqi4.verify_sibm_v4_simulator("v4 Split-SiBM (S -> Om, La)", c_full, t=15, include_omega=True, shots=32)
    assert res_full["qubits"] < 1600
    assert res_full["toffoli_like"] < 175_000
    assert res_full["z_pow_l3_plus"] == 0
    assert res_full["cost_q2t"] < 450_000_000_000

    res_lam = dqi4.verify_inplace_lam_simulator(shots=32, t=15)
    assert res_lam["qubits"] < 1400
    assert res_lam["z_pow_l3_plus"] == 0
    assert res_lam["cost_q2t"] < 350_000_000_000

    res_core = dqi4.verify_inplace_core_simulator(shots=32, t=15)
    assert res_core["z_pow_l3_plus"] == 0


def test_dqi_chien_forney_tower_and_e2e_decoder():
    dqi_cf.verify_classical_chien_forney_tower(200, t=15)

    sf = dqi_cf.verify_standalone_forney_simulator(pos=1337, t=15, shots=32)
    assert sf["toffoli_like"] == 203
    assert sf["z_pow_l3_plus"] == 0

    e2e = dqi_cf.verify_end_to_end_slice_simulator(positions=[0, 42, 1337, 4094], t=15, shots=16)
    assert e2e["z_pow_l3_plus"] == 0
    assert e2e["shots_passed"] == 16


def test_strict_plain_ascii_all_deliverables():
    v3_files = [
        "invsqrt_v3.py",
        "dqi_gf2_tower.py",
        "dqi_ribm_v4.py",
        "dqi_chien_forney_tower.py",
        "BENCHMARK-COMPARISON-REPORT-20.md",
        "BUILD-FRICTION-AND-NEXT-RESEARCH-20.md",
        "benchmark_results_20.json",
        "tests/test_vqcc_v3.py",
    ]
    for rel in v3_files:
        path = ROOT / rel
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "\u2014" not in text, f"Em-dash found in {path}"
            assert "\u2013" not in text, f"En-dash found in {path}"
