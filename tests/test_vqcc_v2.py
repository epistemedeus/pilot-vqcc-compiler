"""Comprehensive pytest verification suite for vqcc-breakthrough-v2 on Google C++20 kickmix.Simulator.

Verifies all three VQCC tracks (`invsqrt`, `dqi`, `dfthcsos`):
- Zero dirty ancillas, zero input corruption, zero phase errors
- Exact mathematical accuracy across exhaustive/classical + km.Simulator suites
- Strict verified improvement over v1/v2 baselines on all three tracks
- Exported `.km` circuit reload & simulation check
- Plain ASCII punctuation check (zero U+2014 em-dashes and zero U+2013 en-dashes) across all deliverables
"""

from __future__ import annotations

import pathlib
import sys
import pytest
import kickmix as km

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import invsqrt_v2
import dqi_gf2_tower
import dqi_ribm_v3
import dfthcsos_qroam_v2


# =====================================================================
# Track I: invsqrt
# =====================================================================

def test_invsqrt_v2_best_and_export():
    c, info = invsqrt_v2.compile_invsqrt_v2("best")
    assert info["all_3133452_worst_ratio"] < 1.0
    ok, sim_ratio = invsqrt_v2.verify_circuit_simulator(c, shots=512, worst_x=info["worst_x"])
    assert ok and sim_ratio < 1.0
    # Strict improvement over v1 baseline (Q=102, Toff=2026, Zrot=34, Cost=230,329.26)
    assert info["qubits"] < 102
    assert info["toffoli_like"] < 2026
    assert info["z_pow_l4_plus"] < 34
    assert info["cost"] < 230_329.26

    # Verify serialized .km artifact loads and passes km.Simulator
    km_path = ROOT / "invsqrt_v2_best.km"
    assert km_path.exists()
    c_loaded = km.Circuit(km_path.read_text(encoding="utf-8"))
    ok2, sim_ratio2 = invsqrt_v2.verify_circuit_simulator(c_loaded, shots=128, worst_x=info["worst_x"])
    assert ok2 and sim_ratio2 < 1.0


def test_invsqrt_v2_compact_and_export():
    c, info = invsqrt_v2.compile_invsqrt_v2("compact")
    assert info["all_3133452_worst_ratio"] < 1.0
    ok, sim_ratio = invsqrt_v2.verify_circuit_simulator(c, shots=512, worst_x=info["worst_x"])
    assert ok and sim_ratio < 1.0
    # Strict improvement over v1 compact (Q=97, Cost=234,267.61) AND v1 best (Cost=230,329.26)
    assert info["qubits"] <= 90
    assert info["cost"] < 230_329.26

    km_path = ROOT / "invsqrt_v2_compact.km"
    assert km_path.exists()
    c_loaded = km.Circuit(km_path.read_text(encoding="utf-8"))
    ok2, sim_ratio2 = invsqrt_v2.verify_circuit_simulator(c_loaded, shots=128, worst_x=info["worst_x"])
    assert ok2 and sim_ratio2 < 1.0


# =====================================================================
# Track II: dqi (RS(4095, 4025) over GF(2^12), t=15)
# =====================================================================

def test_dqi_tower_isomorphism_and_42_toffoli_primitives():
    dqi_gf2_tower.verify_isomorphism(10_000)
    info = dqi_gf2_tower.verify_quantum_primitives(64)
    assert info["tower_mul_toff"] == 42
    assert info["kickmix_builtin_toff"] == 63
    assert info["sum_compute_plus_hmr_uncompute_toff"] == 84


def test_dqi_classical_rs4095_200_vectors():
    dqi_ribm_v3.verify_classical_tower_rs4095(200)


def test_dqi_ribm_v3_full_rs4095_simulator():
    c = dqi_ribm_v3.build_ribm_v3_inplace(t=15)
    res = dqi_ribm_v3.verify_ribm_v3_simulator("v3 pytest", c, t=15, shots=32)
    # Strict breakthrough over v2 (Q=15,953, Toff=313,740, Cost=5,005,094,220) and v1 (13.40B)
    assert res["qubits"] < 2_000
    assert res["toffoli_like"] < 250_000
    assert res["cost"] < 500_000_000
    assert res["vs_v2"] > 10.0
    assert res["vs_v1"] > 30.0


# =====================================================================
# Track III: dfthcsos (Select-Swap QROAM Givens Loader, N=4096, W=16)
# =====================================================================

def test_dfthcsos_qroam_v2_random_v1_and_structured():
    tables = dfthcsos_qroam_v2.make_benchmark_tables(4096, 16)

    # 1. Generic 100% random full-rank 16-bit table
    c_rc, meta_rc = dfthcsos_qroam_v2.build_qroam_v2_cycle(tables["random_full16"], 16, log_lam=2)
    res_rc = dfthcsos_qroam_v2.verify_cycle_simulator(c_rc, tables["random_full16"], 16, meta_rc["use_bit"], shots=128)
    assert res_rc["cost"] < 100_964  # beats v1 on full random 16-bit!

    c_rp, _ = dfthcsos_qroam_v2.build_qroam_v2_persistent(tables["random_full16"], 16, log_lam=2)
    res_rp = dfthcsos_qroam_v2.verify_persistent_simulator(c_rp, tables["random_full16"], 16, shots=128)
    assert res_rp["cost"] < 119_748  # beats v1 persistent on full random 16-bit!

    # 2. Exact v1 benchmark table (14 random + 2 constant bits)
    c_vc, meta_vc = dfthcsos_qroam_v2.build_qroam_v2_cycle(tables["v1_exact"], 16, log_lam=2)
    res_vc = dfthcsos_qroam_v2.verify_cycle_simulator(c_vc, tables["v1_exact"], 16, meta_vc["use_bit"], shots=128)
    assert res_vc["cost"] < 92_960  # beats v1 optimal 92,960!

    c_vp, _ = dfthcsos_qroam_v2.build_qroam_v2_persistent(tables["v1_exact"], 16, log_lam=2)
    res_vp = dfthcsos_qroam_v2.verify_persistent_simulator(c_vp, tables["v1_exact"], 16, shots=128)
    assert res_vp["cost"] < 109_228  # beats v1 persistent 109,228!

    # 3. Structured Double-Factorized Givens-rotation table
    c_sc, meta_sc = dfthcsos_qroam_v2.build_qroam_v2_cycle(tables["structured_df_givens"], 16, log_lam=2)
    res_sc = dfthcsos_qroam_v2.verify_cycle_simulator(c_sc, tables["structured_df_givens"], 16, meta_sc["use_bit"], shots=128)
    assert res_sc["cost"] < 50_000  # > 6.5x vs plain QROM 327,520, > 2x vs v1!

    c_sp, _ = dfthcsos_qroam_v2.build_qroam_v2_persistent(tables["structured_df_givens"], 16, log_lam=2)
    res_sp = dfthcsos_qroam_v2.verify_persistent_simulator(c_sp, tables["structured_df_givens"], 16, shots=128)
    assert res_sp["cost"] < 50_000


# =====================================================================
# Deliverable Hygiene: Zero Em-Dash / En-Dash Across All Files
# =====================================================================

def test_plain_ascii_punctuation_no_unicode_dashes():
    v2_files = [
        "invsqrt_v2.py",
        "dqi_gf2_tower.py",
        "dqi_ribm_v3.py",
        "dfthcsos_qroam_v2.py",
        "BENCHMARK-COMPARISON-REPORT.md",
        "BUILD-FRICTION-AND-NEXT-RESEARCH-19.md",
        "benchmark_results.json",
        "README.md",
        "tests/test_vqcc_v2.py",
    ]
    for rel in v2_files:
        path = ROOT / rel
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert "\u2014" not in text, f"Em-dash U+2014 found in {path}"
            assert "\u2013" not in text, f"En-dash U+2013 found in {path}"
