"""Automated 9-check verification suite (E1-E9) for the three extensions:
  E1. Continuum elliptic parametric identities vs. direct quadrature & 4-band-edge limits.
  E2. Exact algebraic near-critical onset constants c_S^(inf), c_K^(inf) and large-A excesses (100-digit mpmath).
  E3. Finite-size O(1/N^2) convergence of S_max^(N)(A), K_max^(N)(A) to continuum elliptic limits & 1-gap potential realization.
  E4. Mechanism II-A: off-cycle reversible kinetic trap (symbolic blowup + Floquet pole + numerical sweep).
  E5. Mechanism II-B: equal-affinity parallel pathways (symbolic rational Floquet discriminant + finite-rate violations).
  E6. Mechanism II-C: multi-affinity 2-channel mixing (exact onset, K<0 & S<0 thresholds, linear slopes, Theta witnesses).
  E7. General-network perturbation solver cross-check vs. independent finite-difference eigenvalue differentiation.
  E8. Finite-threshold O(A/S_th) expansion, false-positive hazard, and exact two-threshold differential cancellation.
  E9. Vectorized Gillespie single-molecule benchmarks: F1-ATPase (3-state + ADP trap) and Kinesin-1 (4-state 2-cycle).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_TESTS_DIR), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import wb_zolotarev as wz
from extensions import continuum_elliptic as ce
from extensions import finite_threshold_inference as fti
from extensions import multicyclic_breaking as mb


def check_E1_elliptic_identities() -> Dict[str, object]:
    print("Check E1: Continuum elliptic parametric identities vs. direct quadrature...")
    max_S_err = 0.0
    max_K_err = 0.0
    max_P_err = 0.0

    for r in [0.15, 0.35, 0.65, 0.90]:
        d = ce.S_inf_param(r)
        w1, w2, w3 = (r / (1.0 + r)) ** 2, r * r, 1.0
        # Singularity-free substitutions: w = w2 + (w3 - w2) sin^2(th) on [w2, w3],
        # and w = w1 sin^2(th) on [0, w1].
        I0, _ = quad(
            lambda th: 2.0 / np.sqrt(w2 - w1 + (w3 - w2) * np.sin(th) ** 2),
            0.0,
            0.5 * np.pi,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        I1, _ = quad(
            lambda th: 2.0 * (w2 + (w3 - w2) * np.sin(th) ** 2) / np.sqrt(w2 - w1 + (w3 - w2) * np.sin(th) ** 2),
            0.0,
            0.5 * np.pi,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        rho_q = I1 / I0
        K_k = ellipk(d["k2"])
        E_k = ellipe(d["k2"])
        rho_ex = w1 + (w3 - w1) * E_k / K_k
        I_aff, _ = quad(
            lambda th: 2.0 * np.sqrt(w1) * (rho_q - w1 * np.sin(th) ** 2) * np.sin(th)
            / np.sqrt((w2 - w1 * np.sin(th) ** 2) * (w3 - w1 * np.sin(th) ** 2)),
            0.0,
            0.5 * np.pi,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        A_q = 2.0 * (K_k / np.sqrt(w3 - w1)) * I_aff
        max_S_err = max(max_S_err, abs(A_q - d["A"]), abs(rho_q - rho_ex))
        x1, x2, x3 = d["x1"], d["x2"], d["x3"]
        P1 = x1 + x2 + x3
        P2 = x1 ** 2 + x2 ** 2 + x3 ** 2
        max_P_err = max(max_P_err, abs(P1 ** 2 - 2.0 * P2) / (P1 ** 2))

    for s in [0.64, 0.72, 0.85, 0.95]:
        d = ce.K_inf_param(s)
        disc = np.sqrt((s * s + s - 1.0) / s)
        a_v, b_v = 0.5 * (s + disc), 0.5 * (s - disc)
        w1, w2, w3 = b_v, b_v / a_v, 1.0
        K_k = ellipk(d["k2"])
        E_k = ellipe(d["k2"])
        rho_ex = w1 + (w3 - w1) * E_k / K_k
        I_aff, _ = quad(
            lambda th: 2.0 * np.sqrt(w1) * (rho_ex - w1 * np.sin(th) ** 2) * np.sin(th)
            / np.sqrt((w2 - w1 * np.sin(th) ** 2) * (w3 - w1 * np.sin(th) ** 2)),
            0.0,
            0.5 * np.pi,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        A_q = 2.0 * (K_k / np.sqrt(w3 - w1)) * I_aff
        max_K_err = max(max_K_err, abs(A_q - d["A"]))
        x1, x2, x3 = d["x1"], d["x2"], d["x3"]
        P1 = x1 + x2 + x3
        P3 = x1 ** 3 + x2 ** 3 + x3 ** 3
        max_P_err = max(max_P_err, abs(P1 ** 3 - 4.0 * P3) / (P1 ** 3))

    # Threshold limits k^2 -> 0^+
    A_S0 = ce.S_inf_param(1.0 - 1e-10)["A"]
    A_K0 = ce.K_inf_param(ce.PHI_INV + 1e-10)["A"]
    thr_err_S = abs(A_S0 - ce.A_S_INF_STAR)
    thr_err_K = abs(A_K0 - ce.A_K_INF_STAR)

    # Analytic strict monotonicity checks: dA_S/dr < 0 and dA_K/ds > 0
    max_dAS_rel_err = 0.0
    max_dAK_rel_err = 0.0
    for r in [0.05, 0.2, 0.5, 0.8, 0.95]:
        m = (1.0 - r) * (1.0 + r) ** 3 / (1.0 + 2.0 * r)
        ek = float(ellipe(m) / ellipk(m))
        thr = r * r * (r + 2.0) / (r * r + r + 1.0)
        assert ek > np.sqrt(1.0 - m) > thr, f"S mono inequality failed at r={r}"
        an = -4.0 * (r * r + r + 1.0) / (r * (1.0 - r) * (r + 1.0) * (r + 2.0) * np.sqrt(1.0 + 2.0 * r)) * (float(ellipe(m)) - thr * float(ellipk(m)))
        fd = (ce.S_inf_param(r + 1e-7)["A"] - ce.S_inf_param(r - 1e-7)["A"]) / 2e-7
        assert an < 0.0
        max_dAS_rel_err = max(max_dAS_rel_err, abs(an - fd) / abs(fd))
    for s in [0.65, 0.72, 0.82, 0.92, 0.98]:
        disc = np.sqrt((s * s + s - 1.0) / s)
        av, bv = 0.5 * (s + disc), 0.5 * (s - disc)
        m = (av - bv) / (av * (1.0 - bv))
        ek = float(ellipe(m) / ellipk(m))
        den_E = s ** 3 + 4.0 * s * s - 3.0 * s + 2.0
        thr = (1.0 - av) * s * (1.0 - s) * (s + 3.0) / (av * den_E)
        assert ek > np.sqrt(1.0 - m) > thr, f"K mono inequality failed at s={s}"
        an = np.sqrt(av) * np.sqrt(1.0 - bv) * den_E / (2.0 * (1.0 - av) * (1.0 - bv) * (av - bv) ** 2 * s * s) * (float(ellipe(m)) - thr * float(ellipk(m)))
        fd = (ce.K_inf_param(s + 1e-7)["A"] - ce.K_inf_param(s - 1e-7)["A"]) / 2e-7
        assert an > 0.0
        max_dAK_rel_err = max(max_dAK_rel_err, abs(an - fd) / abs(fd))

    # Threshold-boundary regression: S_max_inf and K_max_inf must succeed smoothly near A^*
    prev_S = float(3.0 * np.sqrt(2.0))
    prev_K = 30.0
    for eps in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        vS = ce.S_max_inf(ce.A_S_INF_STAR + eps)
        vK = ce.K_max_inf(ce.A_K_INF_STAR + eps)
        assert vS >= prev_S and vK >= prev_K
        assert abs(vS - (3.0 * np.sqrt(2.0) + ce.C_S_ONSET_EXACT * eps * eps)) < 1e-10
        assert abs(vK - (30.0 + ce.C_K_ONSET_EXACT * eps * eps)) < 1e-9
        prev_S, prev_K = vS, vK

    assert max_S_err < 1e-10, f"max_S_err={max_S_err}"
    assert max_K_err < 1e-10, f"max_K_err={max_K_err}"
    assert max_P_err < 1e-13, f"max_P_err={max_P_err}"
    assert thr_err_S < 1e-9 and thr_err_K < 1e-9
    assert max_dAS_rel_err < 1e-6 and max_dAK_rel_err < 1e-6

    print(
        f"  Check E1 PASSED. max_S_err={max_S_err:.2e}, max_K_err={max_K_err:.2e}, "
        f"max_P_err={max_P_err:.2e}, dA_rel=({max_dAS_rel_err:.2e}, {max_dAK_rel_err:.2e})"
    )
    return {
        "max_S_err": max_S_err,
        "max_K_err": max_K_err,
        "max_P_err": max_P_err,
        "max_dAS_rel_err": max_dAS_rel_err,
        "max_dAK_rel_err": max_dAK_rel_err,
        "thr_err_S": thr_err_S,
        "thr_err_K": thr_err_K,
        "A_S_inf_star": ce.A_S_INF_STAR,
        "A_K_inf_star": ce.A_K_INF_STAR,
        "S_max_inf_6": ce.S_max_inf(6.0),
        "K_max_inf_6": ce.K_max_inf(6.0),
        "passed": True,
    }


def check_E2_high_precision_constants() -> Dict[str, object]:
    print("Check E2: 100-digit mpmath audit of exact onset and large-A excess formulas...")
    res = ce.high_precision_constants_audit()
    assert res["c_S_onset_mp_err"] < 1e-18, f"cS err={res['c_S_onset_mp_err']}"
    assert res["c_K_onset_mp_err"] < 1e-27, f"cK err={res['c_K_onset_mp_err']}"
    assert res["large_A_rows"][-1]["S_rel_err"] < 1e-12
    assert res["large_A_rows"][-1]["K_rel_err"] < 1e-10
    print(
        f"  Check E2 PASSED. cS_err={res['c_S_onset_mp_err']:.2e}, cK_err={res['c_K_onset_mp_err']:.2e}, "
        f"A=36 rel_err=(S:{res['large_A_rows'][-1]['S_rel_err']:.2e}, K:{res['large_A_rows'][-1]['K_rel_err']:.2e})"
    )
    res["passed"] = True
    return res


def check_E3_finite_N_convergence() -> Dict[str, object]:
    print("Check E3: Finite-N O(1/N^2) convergence & 1-gap potential realization...")
    scaling_rows = []
    for A in [4.5, 6.0, 8.0]:
        S_inf = ce.S_max_inf(A)
        K_inf = ce.K_max_inf(A)
        pts = []
        for N in [4, 6, 8, 12, 16]:
            r = ce.finite_N_max_SK(N, A)
            assert r["res_S"] < 1e-10 and r["res_K"] < 1e-10, f"Residual failed N={N}, A={A}: {r}"
            assert r["S_max"] < S_inf + 1e-11 and r["K_max"] < K_inf + 1e-10
            pts.append({
                "N": N,
                "S_max": r["S_max"],
                "K_max": r["K_max"],
                "dS_N2": (S_inf - r["S_max"]) * N * N,
                "dK_N2": (K_inf - r["K_max"]) * N * N,
            })
        # Check monotonic convergence of (inf - finite)*N^2 stabilizing toward finite limit C(A)
        ratio_S = abs(pts[-1]["dS_N2"] - pts[-2]["dS_N2"]) / pts[-1]["dS_N2"]
        ratio_K = abs(pts[-1]["dK_N2"] - pts[-2]["dK_N2"]) / pts[-1]["dK_N2"]
        assert ratio_S < 0.12 and ratio_K < 0.12, f"1/N^2 not stabilized A={A}: {ratio_S}, {ratio_K}"
        scaling_rows.append({"A": A, "S_inf": S_inf, "K_inf": K_inf, "points": pts, "C_S_est": pts[-1]["dS_N2"], "C_K_est": pts[-1]["dK_N2"]})

    # Explicit Jacobi-Doob realization at N=8, A=6.0 matching continuum bound within O(1/N^2)
    jac8 = ce.continuum_lame_realization(8, 6.0)
    assert jac8["poly_err"] is not None and jac8["poly_err"] < 1e-8
    assert jac8["S_rate_err"] is not None and jac8["S_rate_err"] < 1e-12

    # Smooth 3-harmonic Fokker-Planck potential at N=40, A=6.0
    fp40 = ce.continuum_lame_potential_fokker_planck(N=40, A=6.0)
    assert fp40["S_gap_to_inf"] > 0 and fp40["S_gap_to_inf"] < 0.01
    assert fp40["K_gap_to_inf"] > 0 and fp40["K_gap_to_inf"] < 0.2

    print(
        f"  Check E3 PASSED. A=6: C_S~{scaling_rows[1]['C_S_est']:.5f}, C_K~{scaling_rows[1]['C_K_est']:.5f}, "
        f"FP40 S_gap={fp40['S_gap_to_inf']:.4e}, K_gap={fp40['K_gap_to_inf']:.4e}"
    )
    return {"scaling_rows": scaling_rows, "jacobi_N8_A6": jac8, "fp_3harm_N40_A6": fp40, "passed": True}


def check_E4_trap_blowup() -> Dict[str, object]:
    print("Check E4: Mechanism II-A (off-cycle reversible trap)...")
    # Regression guard: build_trap_ring must reject N_ring < 3
    trap_guard_ok = False
    try:
        mb.build_trap_ring(2, 4.0, 0.5, 1.0)
    except ValueError:
        trap_guard_ok = True
    assert trap_guard_ok, "build_trap_ring(2, ...) did not raise ValueError!"
    sym = mb.verify_trap_symbolic()
    sweep = mb.sweep_trap_blowup(N_ring=3, A=2.0, rho=0.5)
    last = sweep["rows"][-1]
    rel_S = abs(last["S_sqrt_gamma"] - sweep["S_asy_coeff"]) / sweep["S_asy_coeff"]
    rel_K = abs(last["K_gamma"] - sweep["K_asy_coeff"]) / sweep["K_asy_coeff"]
    assert rel_S < 0.01 and rel_K < 0.01, f"Trap asymptotics mismatch: {rel_S}, {rel_K}"
    assert last["S_FPT"] > 100.0 and last["K_FPT"] > 1e5
    print(f"  Check E4 PASSED. gamma=1e-4: S={last['S_FPT']:.2f}, K={last['K_FPT']:.1f}, asy_rel=({rel_S:.2e}, {rel_K:.2e})")
    return {"symbolic": sym, "sweep": sweep, "rel_S_last": rel_S, "rel_K_last": rel_K, "passed": True}


def check_E5_equal_affinity_theta() -> Dict[str, object]:
    print("Check E5: Mechanism II-B (equal-affinity parallel pathways)...")
    sym = mb.verify_equal_affinity_theta_symbolic()
    int_wit = mb.exact_integer_equal_affinity_theta()
    floors = mb.universal_unicyclic_floors()
    assert int_wit["S_FPT"] < floors["S_uni_min"] - 0.1
    assert int_wit["K_FPT"] < floors["K_uni_min"] - 1.5

    opt_rows = []
    for A in [2.0, 4.0, 6.0]:
        rS = mb.optimize_equal_affinity_theta(A, target="S", n_starts=18, seed=2026)
        rK = mb.optimize_equal_affinity_theta(A, target="K", n_starts=18, seed=2026)
        for r in (rS, rK):
            assert r["cond_G"] < 5e6, f"Ill-conditioned witness A={A}: cond_G={r['cond_G']}"
            assert r["mp_diff_S"] < 1e-7 and r["mp_diff_K"] < 1e-6, f"mp diff too large A={A}: {r['mp_diff_S']}, {r['mp_diff_K']}"
            assert r["S_FPT"] < floors["S_uni_min"] and r["K_FPT"] < floors["K_uni_min"]
        if A <= 4.0:
            assert rS["violation"] < -0.02, f"Expected S violation at A={A}: {rS['violation']}"
            assert rK["violation"] < -0.5, f"Expected K violation at A={A}: {rK['violation']}"
        opt_rows.append({"A": A, "min_S": rS, "min_K": rK})
    print(
        f"  Check E5 PASSED. Integer Theta (e^A=7): S={int_wit['S_FPT']:.5f}, K={int_wit['K_FPT']:.5f}; "
        f"A=2.0 opt (80-digit): min S={opt_rows[0]['min_S']['S_FPT']:.5f} (cond={opt_rows[0]['min_S']['cond_G']:.2e}), "
        f"min K={opt_rows[0]['min_K']['K_FPT']:.5f} (cond={opt_rows[0]['min_K']['cond_G']:.2e})"
    )
    return {"symbolic": sym, "integer_witness": int_wit, "floors": floors, "opt_rows": opt_rows, "passed": True}


def check_E6_multi_affinity_mixing() -> Dict[str, object]:
    print("Check E6: Mechanism II-C (multi-affinity mixing, K<0, S<0, linear slopes)...")
    thr = mb.verify_2channel_thresholds_symbolic()
    # Check asymptotic slopes at a = 10000
    big = mb.exact_2channel_min(10000.0)
    slope_S_err = abs(big["S_min"] / 10000.0 - thr["slope_S"])
    slope_K_err = abs(big["K_min"] / 10000.0 - thr["slope_K"])
    assert slope_S_err < 1e-3 and slope_K_err < 1e-2, f"Slope mismatch: {slope_S_err}, {slope_K_err}"

    witnesses = mb.construct_multi_affinity_witnesses((5.0, 12.0, 20.0, 30.0, 40.0))
    # Verify finite-rate Theta witnesses break S_uni_min (A2=5), K<0 (A2=20), S<0 (A2=30, 40)
    assert witnesses[0]["S_min_theta"] < 3.65
    assert witnesses[2]["K_min_theta"] < -8.0
    assert witnesses[4]["S_min_theta"] < -4.5 and witnesses[4]["K_min_theta"] < -50.0

    # Verify corrected adiabatic conversion y = eps * a^2 * (1 + exp(-a)) / 2 (with M * A1^2 >> 1)
    a_test, y_test, A1_test, M_test = 10.0, 4.0, 1e-2, 1e7
    eps_test = 2.0 * y_test / (a_test * a_test * (1.0 + np.exp(-a_test)))
    W_test = mb.make_multi_affinity_theta(A1_test, a_test, eps_test, M=M_test)
    r_th = mb.general_network_FPT_SK_mp(W_test, dps=60)
    t_test = float(np.tanh(0.5 * a_test))
    c1_id = 1.0 + (t_test / a_test) * y_test
    c2_id = 2.0 + y_test
    c3_id = a_test * t_test * y_test
    c4_id = a_test * a_test * y_test
    g2_id = c2_id / c1_id
    g3_id = (3.0 * c2_id ** 2 - c1_id * c3_id) / (c1_id ** 2)
    g4_id = (15.0 * c2_id ** 3 - 10.0 * c1_id * c2_id * c3_id + c1_id ** 2 * c4_id) / (c1_id ** 3)
    S_id = float(g3_id / (g2_id ** 1.5))
    K_id = float(g4_id / (g2_id ** 2))
    conv_err_S = abs(float(r_th["S_FPT"]) - S_id)
    conv_err_K = abs(float(r_th["K_FPT"]) - K_id)
    assert conv_err_S < 1e-2 and conv_err_K < 5e-2, f"Adiabatic conv mismatch: {conv_err_S}, {conv_err_K}"

    print(
        f"  Check E6 PASSED. A^(K=0)={thr['A_K0']:.4f}, A^(S=0)={thr['A_S0']:.4f}, "
        f"A2=40 Theta: min S={witnesses[4]['S_min_theta']:.3f}, min K={witnesses[4]['K_min_theta']:.3f}, "
        f"conv_err=({conv_err_S:.2e}, {conv_err_K:.2e})"
    )
    return {
        "thresholds": thr,
        "big_a_check": big,
        "slope_S_err": slope_S_err,
        "slope_K_err": slope_K_err,
        "adiabatic_conv_err_S": conv_err_S,
        "adiabatic_conv_err_K": conv_err_K,
        "witnesses": witnesses,
        "passed": True,
    }


def check_E7_general_solver_vs_fd() -> Dict[str, object]:
    print("Check E7: General-network perturbation solver vs. finite-difference eigenvalues...")
    max_err_S = 0.0
    max_err_K = 0.0
    cases = [
        ("trap_3ring", mb.build_trap_ring(3, 2.5, 0.3, 0.2)),
        ("theta_eq", mb.build_theta_rates([2.0, 1.5, 0.7, 0.8, 3.0], 1.0, 0.5, 2.5, 1.8, 1.2)),
        ("theta_multi", mb.make_multi_affinity_theta(0.5, 6.0, 0.15, M=50.0)),
    ]
    for name, W in cases:
        r_ex = mb.general_network_FPT_SK(W)
        r_fd = mb.general_network_FPT_SK_fd(W, h=1e-4)
        eS = abs(r_ex["S_FPT"] - r_fd["S_FPT"])
        eK = abs(r_ex["K_FPT"] - r_fd["K_FPT"])
        max_err_S = max(max_err_S, eS)
        max_err_K = max(max_err_K, eK)
        assert eS < 1e-6 and eK < 1e-5, f"FD mismatch on {name}: eS={eS}, eK={eK}"

    # Also verify exact_step_cumulants vs ring_moments_from_rates
    kp = np.array([10.0, 8.0, 6.0, 0.3])
    km = np.array([0.8, 1.2, 0.7, 0.3 * np.exp(-6.0) * (10 * 8 * 6) / (0.8 * 1.2 * 0.7)])
    cyc = np.sum(fti.exact_step_cumulants(kp, km), axis=0)
    rm = wz.ring_moments_from_rates(kp, km)
    S_step = float(np.sqrt(rm["A"]) * cyc[2] / (cyc[1] ** 1.5))
    K_step = float(rm["A"] * cyc[3] / (cyc[1] ** 2))
    assert abs(S_step - rm["S_FPT"]) < 1e-12 and abs(K_step - rm["K_FPT"]) < 1e-11
    print(f"  Check E7 PASSED. max_err_S={max_err_S:.2e}, max_err_K={max_err_K:.2e}")
    return {"max_err_S": max_err_S, "max_err_K": max_err_K, "step_vs_floquet_err": abs(S_step - rm["S_FPT"]), "passed": True}


def check_E8_finite_threshold_and_diff() -> Dict[str, object]:
    print("Check E8: Finite-threshold O(A/S_th) expansion, false-positive hazard, & exact diff cancellation...")
    # 0. Regression tests: backward-crossing counterexamples MUST raise ValueError
    ce_cases = [
        ("ref2_neg6_4_4", np.array([np.exp(-6.0), np.exp(4.0), np.exp(4.0)]), np.ones(3), 3.0, np.array([0.0, 1.0, 0.0])),
        ("ref3_neg5_3_4", np.array([np.exp(-5.0), np.exp(3.0), np.exp(4.0)]), np.ones(3), 1.0, np.array([0.0, 1.0, 0.0])),
    ]
    ce_rejected = []
    for cname, ckp, ckm, cS, cpi in ce_cases:
        raised = False
        try:
            fti.exact_finite_Sth_SK(ckp, ckm, cS, pi_init=cpi)
        except ValueError:
            raised = True
        assert raised, f"Counterexample {cname} was NOT rejected!"
        ce_rejected.append(cname)

    # 1. False-positive hazard: uniform 3-ring at A=4.0, S_th=15.0
    kp_u = np.full(3, np.exp(4.0 / 6.0))
    km_u = np.full(3, np.exp(-4.0 / 6.0))
    ex_u15 = fti.exact_finite_Sth_SK(kp_u, km_u, 15.0)
    assert ex_u15["S_fin"] < 3.90972893 < ex_u15["S_inf"], "Expected finite-threshold false positive!"

    # 2. O(A/S_th) convergence on bottleneck 4-ring (A=6.0)
    kp_b = np.array([10.0, 8.0, 6.0, 0.3])
    km_b = np.array([0.8, 1.2, 0.7, 0.3 * np.exp(-6.0) * (10 * 8 * 6) / (0.8 * 1.2 * 0.7)])
    A_b = float(np.sum(np.log(kp_b / km_b)))
    o1_rows = []
    for S_th in [20.0, 40.0, 80.0, 160.0]:
        ex = fti.exact_finite_Sth_SK(kp_b, km_b, S_th)
        o1 = fti.asymptotic_O1_finite_Sth(kp_b, km_b, S_th)
        o1_rows.append({
            "S_th": S_th,
            "S_fin": ex["S_fin"],
            "S_O1": o1["S_O1"],
            "S_err_O1": o1["S_err_O1"],
            "K_fin": ex["K_fin"],
            "K_O1": o1["K_O1"],
            "K_err_O1": o1["K_err_O1"],
            "S_err_scaled": abs(o1["S_err_O1"]) * (S_th ** 2),
            "K_err_scaled": abs(o1["K_err_O1"]) * (S_th ** 2),
        })
    assert abs(o1_rows[-1]["S_err_O1"]) < 2e-3 and abs(o1_rows[-1]["K_err_O1"]) < 0.05

    # 3. Exact differential cancellation to machine precision across random rings (NESS & arbitrary pi_init)
    rng = np.random.default_rng(77)
    max_diff_err_S = 0.0
    max_diff_err_K = 0.0
    for N in [3, 4, 6]:
        for trial in range(5):
            kp_r = np.exp(rng.normal(0.0, 1.2, N))
            km_r = np.exp(rng.normal(0.0, 1.2, N))
            A_r = float(np.sum(np.log(kp_r / km_r)))
            if A_r < 1.0:
                kp_r[0] *= np.exp(2.0 - A_r)
                A_r = float(np.sum(np.log(kp_r / km_r)))
            phi = fti._cycle_potential(kp_r, km_r)
            phi_max = float(np.max(phi) - np.min(phi))
            S1 = phi_max + A_r * 1.5 + 0.37
            S2 = S1 + 3.0 * A_r
            pi_arb = rng.dirichlet(np.ones(N))
            e1 = fti.exact_finite_Sth_SK(kp_r, km_r, S1, pi_init=pi_arb)
            e2 = fti.exact_finite_Sth_SK(kp_r, km_r, S2, pi_init=pi_arb)
            dk = e2["kaps"] - e1["kaps"]
            S_diff = float(np.sqrt(3.0 * A_r) * dk[2] / (dk[1] ** 1.5))
            K_diff = float((3.0 * A_r) * dk[3] / (dk[1] ** 2))
            max_diff_err_S = max(max_diff_err_S, abs(S_diff - e1["S_inf"]))
            max_diff_err_K = max(max_diff_err_K, abs(K_diff - e1["K_inf"]))

    assert max_diff_err_S < 1e-10 and max_diff_err_K < 1e-9, f"Diff err: {max_diff_err_S}, {max_diff_err_K}"

    # 4. Unknown-affinity unicyclic counterexample: A = 6.9 uniform 3-ring at non-commensurate
    #    pairs (25, 65) and (36, 72) falls below both unicyclic floors; commensurate (25, 66.4)
    #    and (36, 70.5) recover (S_inf, K_inf) exactly.
    kp_69 = np.full(3, np.exp(1.15))
    km_69 = np.full(3, np.exp(-1.15))
    unknown_aff_rows = {}
    for label, s1, s2 in [
        ("mismatched_25_65", 25.0, 65.0),
        ("mismatched_36_72", 36.0, 72.0),
        ("matched_25_66p4", 25.0, 66.4),
        ("matched_36_70p5", 36.0, 70.5),
    ]:
        e1 = fti.exact_finite_Sth_SK(kp_69, km_69, s1)
        e2 = fti.exact_finite_Sth_SK(kp_69, km_69, s2)
        dS = s2 - s1
        dk = e2["kaps"] - e1["kaps"]
        S_d = float(np.sqrt(dS) * dk[2] / (dk[1] ** 1.5))
        K_d = float(dS * dk[3] / (dk[1] ** 2))
        unknown_aff_rows[label] = {"S1": s1, "S2": s2, "S_diff": S_d, "K_diff": K_d, "S_inf": e1["S_inf"], "K_inf": e1["K_inf"]}
        if label.startswith("mismatched"):
            assert S_d < 3.90972893 and K_d < 25.09133748, f"Expected false violation for {label}: {(S_d, K_d)}"
        else:
            assert abs(S_d - e1["S_inf"]) < 1e-10 and abs(K_d - e1["K_inf"]) < 1e-9

    print(
        f"  Check E8 PASSED. False-pos uniform 3-ring S(15)={ex_u15['S_fin']:.5f}<3.9097; "
        f"A=6.9 mismatched (25,65)=({unknown_aff_rows['mismatched_25_65']['S_diff']:.5f}, "
        f"{unknown_aff_rows['mismatched_25_65']['K_diff']:.5f}); "
        f"max_diff_err=(S:{max_diff_err_S:.2e}, K:{max_diff_err_K:.2e})"
    )
    return {
        "false_positive_uniform_3ring": {
            "S_th": 15.0,
            "S_fin": ex_u15["S_fin"],
            "S_inf": ex_u15["S_inf"],
            "K_fin": ex_u15["K_fin"],
            "K_inf": ex_u15["K_inf"],
        },
        "unknown_affinity_A6p9_audit": unknown_aff_rows,
        "bottleneck_O1_rows": o1_rows,
        "max_diff_err_S": max_diff_err_S,
        "max_diff_err_K": max_diff_err_K,
        "counterexamples_rejected": ce_rejected,
        "passed": True,
    }


def check_E9_biophysical_gillespie() -> Dict[str, object]:
    print("Check E9: Synthetic Gillespie & exact lifted-chain benchmarks (F1-ATPase & Kinesin-1)...")
    res = fti.run_biophysical_case_studies(n_traj=20000, seed=2026)

    f1 = res["f1_atpase"]
    for label in ["uniform", "low_atp_bottleneck", "adp_inhibited_trap"]:
        th = f1[label]["theory"]
        df = f1[label]["diff_n2_n6"]
        zS = abs(df["S_diff"] - th["S_FPT"]) / df["S_se"]
        zK = abs(df["K_diff"] - th["K_FPT"]) / df["K_se"]
        assert zS < 3.5 and zK < 3.5, f"F1 {label} z-score too large: zS={zS:.2f}, zK={zK:.2f}"

    S_max_inf_14 = ce.S_max_inf(14.0)
    K_max_inf_14 = ce.K_max_inf(14.0)
    assert f1["low_atp_bottleneck"]["theory"]["S_FPT"] < S_max_inf_14
    assert f1["adp_inhibited_trap"]["theory"]["S_FPT"] > S_max_inf_14 + 2.0
    assert f1["adp_inhibited_trap"]["theory"]["K_FPT"] > K_max_inf_14 + 50.0

    kin = res["kinesin1"]
    th_k = kin["theory"]
    pop_36_72 = kin["exact_lifted_S36_S72"]
    df_k = kin["diff_S36_S72"]
    # Gillespie differential estimates must agree with EXACT finite-threshold lifted-chain population values
    zS_k = abs(df_k["S_diff"] - pop_36_72["S_pop"]) / df_k["S_se"]
    zK_k = abs(df_k["K_diff"] - pop_36_72["K_pop"]) / df_k["K_se"]
    assert zS_k < 3.5 and zK_k < 3.5, f"Kinesin z-score vs exact lifted pop too large: zS={zS_k:.2f}, zK={zK_k:.2f}"
    assert th_k["S_FPT"] < 3.90972893 and th_k["K_FPT"] < 25.09133748
    # Verify exact lifted-chain population moments at (25, 65)
    pop_25_65 = kin["exact_lifted_S25_S65"]
    assert abs(pop_25_65["S_pop"] - 3.554052) < 1e-4, f"Mismatch S_pop(25,65): {pop_25_65['S_pop']}"
    assert abs(pop_25_65["K_pop"] - 15.246364) < 1e-3, f"Mismatch K_pop(25,65): {pop_25_65['K_pop']}"
    # Document non-monotonic finite-threshold multicyclic residual bias for S1 <= 144 (delta_S = lcm(4, 18) = 36)
    ladder = kin["residual_bias_ladder"]
    max_abs_bias_S = max(abs(r["bias_S"]) for r in ladder)
    max_abs_bias_K = max(abs(r["bias_K"]) for r in ladder)
    assert max_abs_bias_S > 0.2 and max_abs_bias_K > 2.0

    # Verify long-threshold renewal decay up to S1 = 2304 converges to (S_inf, K_inf)
    long_decay = kin["long_threshold_decay"]
    assert abs(long_decay[-1]["S_pop"] - th_k["S_FPT"]) < 1e-5, f"Long decay S mismatch: {long_decay[-1]}"
    assert abs(long_decay[-1]["K_pop"] - th_k["K_FPT"]) < 1e-4, f"Long decay K mismatch: {long_decay[-1]}"

    # Cross-check renewal upward-ceiling discretization against lifted chain on odd thresholds
    # and check negative-cutoff truncation invariance across L_neg in {32, 64, 96}
    A1_k, A2_k, M_k, eps_k = 4.0, 18.0, 20.0, 0.015
    W_kin_chk = np.zeros((4, 4), dtype=np.float64)
    W_kin_chk[0, 2] = W_kin_chk[2, 0] = M_k
    W_kin_chk[1, 0] = W_kin_chk[0, 1] = M_k
    r1_k = 1.0 / (A1_k * float(np.sinh(0.5 * A1_k)))
    W_kin_chk[2, 1] = r1_k * float(np.exp(0.5 * A1_k))
    W_kin_chk[1, 2] = r1_k * float(np.exp(-0.5 * A1_k))
    W_kin_chk[3, 0] = W_kin_chk[0, 3] = M_k
    W_kin_chk[2, 3] = eps_k
    W_kin_chk[3, 2] = eps_k * float(np.exp(-A2_k))
    for i in range(4):
        W_kin_chk[i, i] = -float(np.sum(W_kin_chk[:, i]) - W_kin_chk[i, i])
    max_odd_dS = 0.0
    max_odd_dK = 0.0
    for s1_odd, s2_odd in [(25.0, 65.0), (37.0, 77.0)]:
        dS_odd = s2_odd - s1_odd
        # exact_lifted_paired_sk maps odd thresholds onto the even jump grid via ceiling
        s1_eff = float(math.ceil(s1_odd / 2.0 - 1e-12) * 2.0)
        s2_eff = float(math.ceil(s2_odd / 2.0 - 1e-12) * 2.0)
        lp = fti.exact_lifted_paired_sk(W_kin_chk, s1_eff, s2_eff, grid_step=2.0, lower_cutoff=64, n_ref=20000)
        rn = fti.kinesin_long_threshold_renewal(W_kin_chk, S1_list=(s1_odd,), dS=dS_odd, lower_cutoff=64, grid_step=2.0)[0]
        max_odd_dS = max(max_odd_dS, abs(rn["S_pop"] - lp["S_pop"]))
        max_odd_dK = max(max_odd_dK, abs(rn["K_pop"] - lp["K_pop"]))
    assert max_odd_dS < 1e-9 and max_odd_dK < 1e-8, f"Odd-threshold mismatch: {max_odd_dS}, {max_odd_dK}"

    rn_32 = fti.kinesin_long_threshold_renewal(W_kin_chk, S1_list=(2304.0,), dS=36.0, lower_cutoff=32, grid_step=2.0)[0]
    rn_96 = fti.kinesin_long_threshold_renewal(W_kin_chk, S1_list=(2304.0,), dS=36.0, lower_cutoff=96, grid_step=2.0)[0]
    trunc_dS = max(abs(rn_32["S_pop"] - long_decay[-1]["S_pop"]), abs(rn_96["S_pop"] - long_decay[-1]["S_pop"]))
    trunc_dK = max(abs(rn_32["K_pop"] - long_decay[-1]["K_pop"]), abs(rn_96["K_pop"] - long_decay[-1]["K_pop"]))
    assert trunc_dS < 1e-8 and trunc_dK < 1e-7, f"Truncation drift too large: {trunc_dS}, {trunc_dK}"

    # Regression guard: same-grid thresholds (25, 26) on grid_step=2.0 must raise ValueError
    for fn_name, call in [
        ("exact_lifted_paired_sk", lambda: fti.exact_lifted_paired_sk(W_kin_chk, 25.0, 26.0, grid_step=2.0)),
        ("kinesin_long_threshold_renewal", lambda: fti.kinesin_long_threshold_renewal(W_kin_chk, S1_list=(25.0,), dS=1.0, grid_step=2.0)),
    ]:
        try:
            call()
            raise AssertionError(f"{fn_name} did not raise ValueError for same-grid thresholds (25, 26)!")
        except ValueError:
            pass

    # Regression guard: one-sided Wald N95 must return inf when population value >= floor
    W_u4 = fti._ring_generator(np.full(3, np.exp(4.0 / 6.0)), np.full(3, np.exp(-4.0 / 6.0)))
    wald_guard = fti.exact_lifted_paired_sk(W_u4, 12.0, 24.0, grid_step=4.0 / 3.0, lower_cutoff=12, n_ref=1000)
    assert wald_guard["S_pop"] >= 3.90972893 and math.isinf(wald_guard["wald_N95_S"])
    assert wald_guard["K_pop"] >= 25.09133748 and math.isinf(wald_guard["wald_N95_K"])

    print(
        f"  Check E9 PASSED. F1 trap S={f1['adp_inhibited_trap']['theory']['S_FPT']:.3f} "
        f"(diff={f1['adp_inhibited_trap']['diff_n2_n6']['S_diff']:.3f}); "
        f"Kinesin (25,65) exact pop=({pop_25_65['S_pop']:.4f}, {pop_25_65['K_pop']:.4f}) vs inf=({th_k['S_FPT']:.4f}, {th_k['K_FPT']:.4f}); "
        f"(36,72) pop=({pop_36_72['S_pop']:.4f}, {pop_36_72['K_pop']:.4f}), diff=({df_k['S_diff']:.4f}, {df_k['K_diff']:.4f}); "
        f"S1=2304 decay=({long_decay[-1]['S_pop']:.6f}, {long_decay[-1]['K_pop']:.6f}); "
        f"odd_diff=({max_odd_dS:.2e}, {max_odd_dK:.2e}); trunc_diff=({trunc_dS:.2e}, {trunc_dK:.2e})"
    )
    res["odd_threshold_cross_check"] = {"max_dS": max_odd_dS, "max_dK": max_odd_dK}
    res["renewal_cutoff_convergence"] = {"max_dS": trunc_dS, "max_dK": trunc_dK}
    res["passed"] = True
    return res


def main() -> None:
    t0 = time.time()
    report = {
        "E1_elliptic_identities": check_E1_elliptic_identities(),
        "E2_high_precision_constants": check_E2_high_precision_constants(),
        "E3_finite_N_convergence": check_E3_finite_N_convergence(),
        "E4_trap_blowup": check_E4_trap_blowup(),
        "E5_equal_affinity_theta": check_E5_equal_affinity_theta(),
        "E6_multi_affinity_mixing": check_E6_multi_affinity_mixing(),
        "E7_general_solver_vs_fd": check_E7_general_solver_vs_fd(),
        "E8_finite_threshold_and_diff": check_E8_finite_threshold_and_diff(),
        "E9_biophysical_gillespie": check_E9_biophysical_gillespie(),
    }
    report["elapsed_seconds"] = float(time.time() - t0)
    out_path = os.path.join(_TESTS_DIR, "extensions_verification_report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nALL 9 EXTENSION VERIFICATION CHECKS PASSED in {report['elapsed_seconds']:.1f}s!")
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
