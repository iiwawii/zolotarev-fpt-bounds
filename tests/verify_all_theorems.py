"""Independent symbolic and numerical verification suite for all 6 theorems
establishing the General-N Wampler-Barato Skewness and Kurtosis Conjectures
and the exact N=2 upper bounds.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_TESTS_DIR), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
from scipy.optimize import brentq
import sympy as sp

import wb_zolotarev as wz


def check_1_hermitian_tilt() -> Dict[str, object]:
    """Check 1 (Theorem 1): Verify Hermitian tilt H_theta and Floquet determinant identity."""
    print("Check 1: Theorem 1 Hermitian tilt & characteristic polynomial (N=2..5)...")
    t, z, theta = sp.symbols("t z theta", real=True)
    for N in [2, 3, 4, 5]:
        kp = sp.symbols(f"kp0:{N}", positive=True)
        km = sp.symbols(f"km0:{N}", positive=True)
        Gp = sp.prod(kp)
        Gm = sp.prod(km)
        A = sp.log(Gp / Gm)

        # Generator L(z): L[j, i] = rate(i -> j), tilt e^z on N-1 -> 0, e^-z on 0 -> N-1
        L = sp.zeros(N, N)
        for i in range(N):
            j = (i + 1) % N
            ez_p = sp.exp(z) if i == N - 1 else 1
            ez_m = sp.exp(-z) if i == N - 1 else 1
            L[j, i] += kp[i] * ez_p
            L[i, i] -= kp[i]
            L[i, j] += km[i] * ez_m
            L[j, j] -= km[i]

        # Determinant identity: det(t I - L(z)) - det(t I - L(0)) == -Gp*(e^z - 1) - Gm*(e^-z - 1)
        L0 = L.subs(z, 0)
        det_diff = sp.expand((t * sp.eye(N) - L).det() - (t * sp.eye(N) - L0).det())
        expected_diff = sp.expand(-Gp * (sp.exp(z) - 1) - Gm * (sp.exp(-z) - 1))
        assert sp.simplify(det_diff - expected_diff) == 0, f"Det diff failed for N={N}"

        # Similarity D = diag(d_0, ..., d_{N-1})
        d = [sp.Integer(1)]
        for i in range(N - 1):
            d.append(d[-1] * sp.sqrt(kp[i] / km[i]))
        D = sp.diag(*d)
        Dinv = sp.diag(*[1 / x for x in d])

        H_theta = sp.simplify(Dinv * L.subs(z, -A / 2 + sp.I * theta) * D)
        # Check Hermiticity: H_theta^* == H_theta (using conjugate with real symbols)
        H_dag = H_theta.H
        # Evaluate numerically at random positive rates & theta to also bypass sqrt branch quirks, plus symbolic
        subs_num = {kp[i]: float(1.3 + 0.4 * i) for i in range(N)}
        subs_num.update({km[i]: float(0.4 + 0.15 * i) for i in range(N)})
        subs_num[theta] = 0.73
        H_num = np.array(H_theta.subs(subs_num).evalf(), dtype=np.complex128)
        assert np.max(np.abs(H_num - H_num.conj().T)) < 1e-13, f"H_theta not Hermitian N={N}"

        # Verify quadratic form -v^* H_theta v = sum |sqrt(kp_i) v_i - sqrt(km_i) v_{i+1}|^2
        # using symbolic complex vectors v_r + I*v_i (with wrap-around factor e^{-i theta} on v_0)
        vr = sp.symbols(f"vr0:{N}", real=True)
        vi = sp.symbols(f"vi0:{N}", real=True)
        v = sp.Matrix([vr[i] + sp.I * vi[i] for i in range(N)])
        qf_mat = sp.expand(-(v.H * H_theta * v)[0, 0])
        qf_sum = sp.Integer(0)
        for i in range(N - 1):
            term = sp.sqrt(kp[i]) * v[i] - sp.sqrt(km[i]) * v[i + 1]
            qf_sum += term * sp.conjugate(term)
        term_wrap = sp.sqrt(kp[N - 1]) * v[N - 1] - sp.sqrt(km[N - 1]) * sp.exp(-sp.I * theta) * v[0]
        qf_sum += term_wrap * sp.conjugate(term_wrap)
        # Check numerically + symbolically on real parts / exp(A/2) substitution
        subs_num.update({vr[i]: float(0.3 * i - 0.5) for i in range(N)})
        subs_num.update({vi[i]: float(0.2 * i + 0.1) for i in range(N)})
        val_mat = complex(qf_mat.subs(subs_num).evalf())
        val_sum = complex(qf_sum.subs(subs_num).evalf())
        assert abs(val_mat - val_sum) < 1e-12, f"Quadratic form mismatch N={N}"
        # Symbolic check for N <= 3
        if N <= 3:
            assert sp.simplify(sp.re(qf_mat - qf_sum)) == 0 and sp.simplify(sp.im(qf_mat - qf_sum)) == 0

    print("  Check 1 PASSED.")
    return {"N_checked": [2, 3, 4, 5], "passed": True}


def check_2_cumulant_formulas() -> Dict[str, object]:
    """Check 2 (Theorem 1): Verify exact symbolic cumulant formulas T2, T3, T4 and 1-stage s(a), k(a)."""
    print("Check 2: Exact symbolic cumulant formulas T2, T3, T4...")
    u, u2, u3, u4, c = sp.symbols("u u2 u3 u4 c")
    x = u - u2 * u ** 2 + u3 * u ** 3 - u4 * u ** 4
    xp = sp.diff(x, u)
    # Since R(-u) = cosh(A/2) - sinh(A/2)*x(u), we have:
    # R(-u)^2 - 1 = sinh^2(A/2) * (1 - 2*c*x + x^2) where c = coth(A/2), so
    # g'(u) = d/du [A/2 - acosh(R(-u))] = x'(u) / sqrt(1 - 2*c*x + x^2).
    gp = xp / sp.sqrt(1 - 2 * c * x + x ** 2)
    ser_gp = sp.series(gp, u, 0, 4).removeO()
    ser_g = sp.integrate(ser_gp, u)
    poly = sp.Poly(ser_g, u)

    T1 = sp.simplify(poly.nth(1))
    T2 = sp.simplify(2 * poly.nth(2))
    T3 = sp.simplify(6 * poly.nth(3))
    T4 = sp.simplify(24 * poly.nth(4))

    assert sp.simplify(T1 - 1) == 0, f"T1={T1}"
    v = c - 2 * u2
    assert sp.simplify(T2 - v) == 0, f"T2={T2}"
    assert sp.simplify(T3 - (3 * c * v - 1 + 6 * u3)) == 0, f"T3={T3}"
    expected_T4 = 3 * c * v ** 2 + (12 * c ** 2 - 6) * v - 3 * c + 24 * (c * u3 - u4)
    assert sp.simplify(T4 - expected_T4) == 0, f"T4={T4}"

    # Verify 1-stage (u2=u3=u4=0 -> v = c_a)
    a, ca = sp.symbols("a ca", positive=True)
    T2_1 = T2.subs({u2: 0, c: ca})
    T3_1 = T3.subs({u2: 0, u3: 0, c: ca})
    T4_1 = T4.subs({u2: 0, u3: 0, u4: 0, c: ca})
    s_1 = sp.sqrt(a) * T3_1 / (T2_1 ** sp.Rational(3, 2))
    k_1 = a * T4_1 / (T2_1 ** 2)
    assert sp.simplify(s_1 - sp.sqrt(a) * (3 * ca ** 2 - 1) / ca ** sp.Rational(3, 2)) == 0
    assert sp.simplify(k_1 - a * (15 * ca - 9 / ca)) == 0

    # Also cross-check g(u) = A/2 - arccosh(cosh(A/2) - sinh(A/2)*x(u)) numerically against ser_g
    A_num, u2_num, u3_num, u4_num = 3.2, 0.14, 0.03, 0.004
    c_num = 1.0 / np.tanh(A_num / 2.0)
    u_test = 1e-3
    x_val = u_test - u2_num * u_test**2 + u3_num * u_test**3 - u4_num * u_test**4
    g_exact = A_num / 2.0 - np.arccosh(np.cosh(A_num / 2.0) - np.sinh(A_num / 2.0) * x_val)
    g_ser = float(ser_g.subs({c: c_num, u2: u2_num, u3: u3_num, u4: u4_num, u: u_test}).evalf())
    assert abs(g_exact - g_ser) < 1e-13, f"g_exact={g_exact}, g_ser={g_ser}"

    print("  Check 2 PASSED.")
    return {"passed": True}


def check_3_vandermonde_kkt() -> Dict[str, object]:
    """Check 3 (Lemma 2.1 & Theorem 3): Symbolic Hadamard extremum Jacobian & Vandermonde KKT formulas."""
    print("Check 3: Symbolic Lemma 2.1 (d=2..5) & Vandermonde KKT multipliers (d=3..6, all j0)...")
    t = sp.Symbol("t")
    for d in [2, 3, 4, 5]:
        r_abs = sp.symbols(f"r1:{d}", positive=True)
        rhos = [-x for x in r_abs]
        # Jacobian J[m-1, k-2] = (-1)^m * rho_m^k for m=1..d-1, k=2..d
        J = sp.Matrix(d - 1, d - 1, lambda row, col: ((-1) ** (row + 1)) * (rhos[row] ** (col + 2)))
        sub_ord = {r_abs[idx]: float(idx + 1.5) for idx in range(d - 1)}
        for j in range(1, d):
            rhoj = rhos[j - 1]
            Wj = ((-1) ** j) * (t ** 2) / (rhoj ** 2)
            for l in range(1, d):
                if l != j:
                    rhol = rhos[l - 1]
                    Wj *= (t - rhol) / (rhoj - rhol)
            assert sp.simplify(Wj.subs(t, 0)) == 0
            assert sp.simplify(sp.diff(Wj, t).subs(t, 0)) == 0
            for m_idx in range(1, d):
                expected = (-1) ** j if m_idx == j else 0
                assert sp.simplify(Wj.subs(t, rhos[m_idx - 1]) - expected) == 0
            poly_W = sp.Poly(sp.expand(Wj), t)
            col_vec = sp.Matrix([poly_W.nth(k) for k in range(2, d + 1)])
            e_j = sp.Matrix([1 if m_idx == j else 0 for m_idx in range(1, d)])
            res_J = J * col_vec - e_j
            for entry in res_J:
                assert sp.simplify(entry) == 0, f"Lemma 2.1 inverse Jacobian failed d={d}, j={j}"
            da2_dgj = float(poly_W.nth(2).subs(sub_ord))
            assert da2_dgj < 0, f"Lemma 2.1 da2/dgj not negative d={d}, j={j}: {da2_dgj}"

    gamma = sp.Symbol("gamma")
    for d in [3, 4, 5, 6]:
        # Strictly negative ordered symbols via positive abs values r_1 < r_2 < ... < r_{d-1}, rho_j = -r_j
        r_abs = sp.symbols(f"r1:{d}", positive=True)  # r_abs[0] = |rho_1|, ..., r_abs[d-2] = |rho_{d-1}|
        rhos = [-x for x in r_abs]

        for j0 in range(1, d):  # 1-based j0 in {1..d-1}
            active = [j for j in range(1, d) if j != j0]  # 1-based indices
            m_sz = len(active)  # d - 2
            # Build (d-2) x (d-2) matrix M[k-3, idx] = (-1)^j * rho_j^k for k=3..d
            M = sp.Matrix(m_sz, m_sz, lambda row, col: ((-1) ** active[col]) * (rhos[active[col] - 1] ** (row + 3)))
            rhs_S = sp.Matrix([1 if row == 0 else 0 for row in range(m_sz)])
            rhs_K = sp.Matrix([1 if row == 0 else (-gamma if row == 1 else 0) for row in range(m_sz)])

            # Solve symbolically (fast for d <= 5; for d=6 evaluate/check directly via Vandermonde product!)
            # Actually check both by substituting closed-form Lagrange formula into M * lam - rhs == 0!
            # Wait: checking M * lam_formula == rhs is O(d^2) polynomial verification and proves uniqueness
            # since det(M) = prod (-1)^j * prod rho_j^3 * prod_{a>b} (rho_a - rho_b) != 0!
            lam_S_formula = []
            lam_K_formula = []
            for pos, j in enumerate(active, start=1):
                rj = r_abs[j - 1]
                rhoj = rhos[j - 1]
                Lj0 = sp.Integer(1)
                sum_inv = sp.Integer(0)
                for l in active:
                    if l != j:
                        rhol = r_abs[l - 1] * (-1)
                        Lj0 *= (-rhol) / (rhoj - rhol)
                        sum_inv += 1 / r_abs[l - 1]
                lj_S = ((-1) ** (j + 1)) * Lj0 / (rj ** 3)
                lj_K = lj_S * (1 - gamma * sum_inv)
                lam_S_formula.append(lj_S)
                lam_K_formula.append(lj_K)

            res_S = M * sp.Matrix(lam_S_formula) - rhs_S
            res_K = M * sp.Matrix(lam_K_formula) - rhs_K
            for entry in res_S:
                assert sp.simplify(entry) == 0, f"KKT Skewness formula failed d={d}, j0={j0}"
            for entry in res_K:
                assert sp.simplify(entry) == 0, f"KKT Kurtosis formula failed d={d}, j0={j0}"

            # Also check numerical sign for ordered 0 > rho_1 > ... > rho_{d-1}
            sub_ordered = {r_abs[idx]: float(idx + 1.5) for idx in range(d - 1)}
            # Choose gamma small enough that 1 - gamma * sum_{all} 1/r_l > 0
            tot_inv = sum(1.0 / sub_ordered[x] for x in r_abs)
            sub_ordered[gamma] = 0.5 / tot_inv
            for pos, j in enumerate(active, start=1):
                val_S = float(lam_S_formula[pos - 1].subs(sub_ordered))
                val_K = float(lam_K_formula[pos - 1].subs(sub_ordered))
                expected_sgn = (-1) ** (j + pos)
                assert val_S * expected_sgn > 0, f"Sign mismatch S d={d} j0={j0}"
                assert val_K * expected_sgn > 0, f"Sign mismatch K d={d} j0={j0}"

    # Verify corrected Chebyshev normalization beta_d = sinh(A/(2d)) / (d * sinh(A/2))
    A_sym = sp.Symbol("A", positive=True)
    for d in [2, 3, 4, 5]:
        beta_d = sp.sinh(A_sym / (2 * d)) / (d * sp.sinh(A_sym / 2))
        Td_norm = sp.chebyshevt(d, sp.cosh(A_sym / (2 * d)) + beta_d * t)
        assert sp.simplify((Td_norm.subs(t, 0) - sp.cosh(A_sym / 2)).rewrite(sp.exp)) == 0, f"Td_norm(0) failed d={d}"
        assert sp.simplify((sp.diff(Td_norm, t).subs(t, 0) - 1).rewrite(sp.exp)) == 0, f"Td_norm'(0) failed d={d}"
        a2_d = sp.Rational(1, 2) * sp.diff(Td_norm, t, 2).subs(t, 0)
        u2_d = sp.sinh(A_sym / 2) * a2_d
        v_d_expr = sp.coth(A_sym / 2) - 2 * u2_d
        assert sp.simplify((v_d_expr - sp.coth(A_sym / (2 * d)) / d).rewrite(sp.exp)) == 0, f"v_d failed d={d}"

    # Verify Theorem 3 Step (1) IFT Vandermonde full row rank (|A| <= d-3) & tangent P in ker(DG_A)
    for d in [3, 4, 5, 6]:
        r_abs = sp.symbols(f"r_ift1:{d}", positive=True)
        rhos = [-x for x in r_abs]
        # Take any |A| = d - 3 active critical points (e.g., omit j = d-2, d-1)
        active_sub = list(range(1, d - 1))[: d - 3]
        if len(active_sub) > 0:
            # Square leading submatrix of DG_A wrt (a_3, ..., a_{3+|A|-1}): M[row, col] = (-1)^j * rho_j^(3+col)
            DG_sq = sp.Matrix(
                len(active_sub),
                len(active_sub),
                lambda row, col: ((-1) ** active_sub[row]) * (rhos[active_sub[row] - 1] ** (3 + col)),
            )
            sub_ord = {r_abs[idx]: float(idx + 1.5) for idx in range(d - 1)}
            assert abs(float(DG_sq.det().subs(sub_ord))) > 1e-12, f"IFT Jacobian singular d={d}"
        P_t = t ** 3
        for j in active_sub:
            P_t *= 1 - t / rhos[j - 1]
        P_poly = sp.Poly(sp.expand(P_t), t)
        assert P_poly.degree() == 3 + len(active_sub) <= d
        assert sp.simplify(P_poly.nth(3) - 1) == 0
        for j in active_sub:
            assert sp.simplify(P_t.subs(t, rhos[j - 1])) == 0

    # Verify Lemma 2.1 degree-raising homotopy identity for d in {3, 4, 5}
    for d in [3, 4, 5]:
        r_abs = sp.symbols(f"r_dr1:{d}", positive=True)
        rhos = [-x for x in r_abs]
        inv_r = [1 / x for x in r_abs]

        def _W_and_C(j_idx):
            rhoj = rhos[j_idx - 1]
            Wj = ((-1) ** j_idx) * (t ** 2) / (rhoj ** 2)
            Cj = ((-1) ** (j_idx + 1)) / (rhoj ** 2)
            for l_idx in range(1, d):
                if l_idx != j_idx:
                    rhol = rhos[l_idx - 1]
                    Wj *= (t - rhol) / (rhoj - rhol)
                    Cj *= (-rhol) / (rhoj - rhol)
            return Wj, Cj

        W1, C1 = _W_and_C(1)
        Wlast, Clast = _W_and_C(d - 1)
        lhs = sp.expand((Clast / C1) * W1 - Wlast)
        rhs = Clast * (inv_r[0] - inv_r[-1]) * (t ** 3)
        for l_idx in range(2, d - 1):
            rhs *= 1 + inv_r[l_idx - 1] * t
        assert sp.simplify(lhs - sp.expand(rhs)) == 0, f"Degree-raising identity failed d={d}"

    print("  Check 3 PASSED.")
    return {
        "lemma21_d_checked": [2, 3, 4, 5],
        "d_checked": [3, 4, 5, 6],
        "beta_d_checked": [2, 3, 4, 5],
        "ift_and_homotopy_checked": True,
        "passed": True,
    }


def check_4_variational_and_concavity() -> Dict[str, object]:
    """Check 4 (Theorem 4): Symbolic W(t) cancellation & numerical verification of du3/dv, u3''(v),
    phi''(v), and T4''(v) < -6(m-2)v <= 0 across m in {2,3,4,5,8,12}.
    """
    print("Check 4: Theorem 4 variational identities & strict concavity...")
    t = sp.Symbol("t")
    for m in [2, 3, 4]:
        # Positive inverse critical points r_1 > ... > r_{m-1} > r_m > 0
        rs = sp.symbols(f"r1:{m+1}", positive=True)
        rhos = [-1 / r for r in rs]
        # Z'(t) = prod_{j=1}^m (1 - t/rho_j) = prod (1 + r_j t)
        Zp = sp.prod(1 + r * t for r in rs)
        Zpp = sp.diff(Zp, t)
        # C_m = 1 / (rho_m^2 * prod_{j=1}^{m-1} (|rho_m|/|rho_j| - 1))
        Cm = 1 / (rhos[-1] ** 2 * sp.prod(rs[j] / rs[-1] - 1 for j in range(m - 1)))
        W = -Cm * t ** 2 * sp.prod(1 + rs[j] * t for j in range(m - 1))
        Wp = sp.diff(W, t)

        # Verify W(rho_j) = 0 for j < m, and (-1)^m W(rho_m) = 1
        for j in range(m - 1):
            assert sp.simplify(W.subs(t, rhos[j])) == 0
        assert sp.simplify(((-1) ** m) * W.subs(t, rhos[-1]) - 1) == 0

        # Verify exact cancellation dr_j/dh = -W'(rho_j)/(rho_j^2 Z''(rho_j)) == C_m / (1 - r_m/r_j)
        for j in range(m - 1):
            drj_dh = sp.simplify(-Wp.subs(t, rhos[j]) / (rhos[j] ** 2 * Zpp.subs(t, rhos[j])))
            expected = Cm / (1 - rs[-1] / rs[j])
            assert sp.simplify(drj_dh - expected) == 0, f"dr_j/dh cancellation failed m={m}, j={j}"

    # Numerical finite-difference checks across m in {2,3,4,5,8,12} and multiple (A, h)
    max_rel_du3 = 0.0
    max_rel_u3_2 = 0.0
    max_rel_phi_2 = 0.0
    worst_T4_margin = -1e9  # max of (T4''(v) + 6*(m-2)*v), must be < 0

    for m in [2, 3, 4, 5, 8, 12]:
        for A in [1.0, 4.0, 8.5, 16.0]:
            c = 1.0 / np.tanh(A / 2.0)
            sA = float(np.sinh(A / 2.0))
            for h in [1.5, 5.0, 25.0]:
                dh = h * 1e-3
                p0 = wz.solve_zolotarev_lower(m, A, h - dh)
                p1 = wz.solve_zolotarev_lower(m, A, h)
                p2 = wz.solve_zolotarev_lower(m, A, h + dh)

                r_norm = 1.0 / (p1["alpha"] * np.abs(p1["rhos"]))
                rp = r_norm[:-1]
                rm = float(r_norm[-1])
                E1p = float(np.sum(rp))
                E2p = float(0.5 * (E1p ** 2 - np.sum(rp ** 2)))

                du3_exact = -0.5 * sA * E1p
                dphi_exact = -0.5 * sA * (c * E1p - sA * E2p)
                u3_2_exact = -0.25 * float(np.sum(1.0 / (1.0 - rm / rp)))
                phi_2_exact = -0.25 * float(np.sum((c - sA * (E1p - rp)) / (1.0 - rm / rp)))

                def _exact_first_derivs(pt):
                    rn = 1.0 / (pt["alpha"] * np.abs(pt["rhos"]))
                    r_sub = rn[:-1]
                    e1 = float(np.sum(r_sub))
                    e2 = float(0.5 * (e1 ** 2 - np.sum(r_sub ** 2)))
                    return -0.5 * sA * e1, -0.5 * sA * (c * e1 - sA * e2)

                du3_0, dphi_0 = _exact_first_derivs(p0)
                du3_2, dphi_2 = _exact_first_derivs(p2)

                v0, v1, v2 = p0["T2"], p1["T2"], p2["T2"]
                du3_fd = (p2["u3"] - p0["u3"]) / (v2 - v0)
                dphi_fd = (p2["cu3_minus_u4"] - p0["cu3_minus_u4"]) / (v2 - v0)
                u3_2_fd = (du3_2 - du3_0) / (v2 - v0)
                phi_2_fd = (dphi_2 - dphi_0) / (v2 - v0)

                rel1 = abs(du3_exact - du3_fd) / max(1e-12, abs(du3_exact))
                rel1b = abs(dphi_exact - dphi_fd) / max(1e-12, abs(dphi_exact))
                rel2 = abs(u3_2_exact - u3_2_fd) / max(1e-12, abs(u3_2_exact))
                rel3 = abs(phi_2_exact - phi_2_fd) / max(1e-12, abs(phi_2_exact))
                max_rel_du3 = max(max_rel_du3, rel1, rel1b)
                max_rel_u3_2 = max(max_rel_u3_2, rel2)
                max_rel_phi_2 = max(max_rel_phi_2, rel3)

                assert rel1 < 1e-5 and rel1b < 1e-5, f"first-deriv mismatch m={m} A={A} h={h}: {rel1}, {rel1b}"
                assert rel2 < 1e-5, f"u3''(v) mismatch m={m} A={A} h={h}: {rel2}"
                assert rel3 < 1e-5, f"phi''(v) mismatch m={m} A={A} h={h}: {rel3}"

                T4_2 = 6.0 * c + 24.0 * phi_2_exact
                margin = T4_2 + 6.0 * (m - 2) * v1
                worst_T4_margin = max(worst_T4_margin, margin)
                assert margin < 0.0, f"T4'' bound violated at m={m} A={A} h={h}: {margin}"

    print(
        f"  Check 4 PASSED. max_rel_du3={max_rel_du3:.2e}, max_rel_u3_2={max_rel_u3_2:.2e}, "
        f"max_rel_phi_2={max_rel_phi_2:.2e}, worst(T4''+6(m-2)v)={worst_T4_margin:.4e}"
    )
    return {
        "max_rel_du3": max_rel_du3,
        "max_rel_u3_2": max_rel_u3_2,
        "max_rel_phi_2": max_rel_phi_2,
        "worst_T4_margin": worst_T4_margin,
        "passed": True,
    }


def check_5_monte_carlo_10000() -> Dict[str, object]:
    """Check 5 (Theorem 5): 10,000 random & adversarial N-state Markov rings across N in {2..15}."""
    print("Check 5: 10,000-ring stress test across N in {2,3,4,5,6,8,10,15}...")
    rng = np.random.default_rng(20261126)
    Ns = [2, 3, 4, 5, 6, 8, 10, 15]
    per_N = 1250  # 8 * 1250 = 10,000 rings

    min_S_margin = float("inf")
    min_K_margin = float("inf")
    n_tested = 0

    for N in Ns:
        # Precompute rough crossover A for this N (approx 2.2 * N)
        a_cross_approx = 2.2 * N
        for t_idx in range(per_N):
            mode = t_idx % 4
            if mode == 0:
                # Uniformly log-spaced affinity in [0.05, 35]
                A = float(np.exp(rng.uniform(np.log(0.05), np.log(35.0))))
                lp = rng.normal(0.0, 2.5, N)
                af = rng.dirichlet(np.ones(N)) * A
            elif mode == 1:
                # Near crossover affinity with extreme rate spread (targeting Zolotarev boundary)
                A = float(np.clip(a_cross_approx * rng.uniform(0.65, 1.35), 0.1, 35.0))
                lp = rng.normal(0.0, 4.0, N)
                af = rng.dirichlet(np.full(N, 0.25)) * A
            elif mode == 2:
                # Near-uniform with 1-2 perturbed bonds (probing near endpoints & crossover)
                A = float(np.clip(a_cross_approx * rng.uniform(0.8, 1.25), 0.1, 35.0))
                lp = rng.normal(0.0, 0.4, N)
                lp[0] += rng.normal(0.0, 3.0)
                af = np.full(N, A / N) + rng.normal(0.0, 0.3, N)
                af = af - np.mean(af) + A / N
            else:
                # Negative local bond affinities allowed (sum == A)
                A = float(rng.uniform(0.5, 25.0))
                lp = rng.normal(0.0, 2.0, N)
                af = rng.normal(A / N, 1.5, N)
                af = af - np.mean(af) + A / N

            lm = lp - af
            sh = 0.5 * (float(np.max(np.concatenate([lp, lm]))) + float(np.min(np.concatenate([lp, lm]))))
            kp = np.exp(lp - sh)
            km = np.exp(lm - sh)
            rm = wz.ring_moments_from_rates(kp, km)

            env_S = min(wz.s_1stage(A / n) for n in range(1, N + 1))
            env_K = min(wz.k_1stage(A / n) for n in range(1, N + 1))

            s_margin = rm["S_FPT"] - env_S
            k_margin = rm["K_FPT"] - env_K
            if s_margin < min_S_margin:
                min_S_margin = s_margin
            if k_margin < min_K_margin:
                min_K_margin = k_margin

            assert s_margin >= -1e-11, f"Skewness violation! N={N}, A={A}, margin={s_margin}"
            assert k_margin >= -1e-10, f"Kurtosis violation! N={N}, A={A}, margin={k_margin}"
            n_tested += 1

    # Explicit fast-transition limit check for Theorem 5 (N=5, n*=2 minimizing envelope at A=4.5)
    # Fast symmetric equilibration on 3 consecutive edges (M=1e6) merges 4 states into 1 cluster,
    # with compensated exit rates yielding an effective uniform 2-state ring of affinity A_ft.
    A_ft = 4.5
    M_fast = 1e6
    kp_ft = np.array([4.0 * np.exp(A_ft / 4.0), np.exp(A_ft / 4.0), M_fast, M_fast, M_fast])
    km_ft = np.array([np.exp(-A_ft / 4.0), 4.0 * np.exp(-A_ft / 4.0), M_fast, M_fast, M_fast])
    rm_ft = wz.ring_moments_from_rates(kp_ft, km_ft)
    env_S_ft = min(wz.s_1stage(A_ft / n) for n in range(1, 6))
    env_K_ft = min(wz.k_1stage(A_ft / n) for n in range(1, 6))
    assert abs(env_S_ft - wz.s_1stage(A_ft / 2.0)) < 1e-12
    assert abs(env_K_ft - wz.k_1stage(A_ft / 2.0)) < 1e-12
    ft_S_err = abs(rm_ft["S_FPT"] - env_S_ft)
    ft_K_err = abs(rm_ft["K_FPT"] - env_K_ft)
    assert ft_S_err < 1e-4 and ft_K_err < 1e-4, f"Fast-transition limit err: {ft_S_err}, {ft_K_err}"

    # Explicit single-stage (n* = 1) fast-transition limit check for N in {2, 4, 7}
    A_n1 = 4.0
    max_n1_S_err = 0.0
    max_n1_K_err = 0.0
    for N_n1 in [2, 4, 7]:
        kp_n1 = np.full(N_n1, M_fast, dtype=np.float64)
        km_n1 = np.full(N_n1, M_fast, dtype=np.float64)
        kp_n1[0] = N_n1 * np.exp(A_n1 / 2.0)
        km_n1[0] = N_n1 * np.exp(-A_n1 / 2.0)
        rm_n1 = wz.ring_moments_from_rates(kp_n1, km_n1)
        err_s = abs(rm_n1["S_FPT"] - wz.s_1stage(A_n1))
        err_k = abs(rm_n1["K_FPT"] - wz.k_1stage(A_n1))
        max_n1_S_err = max(max_n1_S_err, err_s)
        max_n1_K_err = max(max_n1_K_err, err_k)
        assert err_s < 1e-4 and err_k < 1e-3, f"n*=1 limit failed N={N_n1}: {err_s}, {err_k}"

    print(f"  Check 5 PASSED ({n_tested} rings). min_S_margin={min_S_margin:+.3e}, min_K_margin={min_K_margin:+.3e}, max_n1_err=({max_n1_S_err:.2e},{max_n1_K_err:.2e})")
    return {
        "n_tested": n_tested,
        "min_S_margin": min_S_margin,
        "min_K_margin": min_K_margin,
        "fast_transition_N5_n2_S_err": ft_S_err,
        "fast_transition_N5_n2_K_err": ft_K_err,
        "fast_transition_n1_max_S_err": max_n1_S_err,
        "fast_transition_n1_max_K_err": max_n1_K_err,
        "passed": True,
    }


def check_6_N2_exact_upper_bounds() -> Dict[str, object]:
    """Check 6 (Theorem 6): Symbolic N=2 exact upper bounds & explicit positive-rate Markov rings."""
    print("Check 6: Theorem 6 exact closed-form N=2 upper bounds & explicit rings...")
    A, c, v = sp.symbols("A c v", positive=True)

    # For N=2: u3=u4=0 => T2=v, T3=3cv-1, T4=3cv^2+(12c^2-6)v-3c
    # S_2(v) = sqrt(A)*(3cv-1)/v^(3/2): d/dv S_2 = sqrt(A) * (3/2) * (1 - c v)/v^(5/2) -> max at v_S* = 1/c = tanh(A/2)
    T3_2 = 3 * c * v - 1
    T4_2 = 3 * c * v ** 2 + (12 * c ** 2 - 6) * v - 3 * c
    S_2 = sp.sqrt(A) * T3_2 / (v ** sp.Rational(3, 2))
    K_2 = A * T4_2 / (v ** 2)

    dS_dv = sp.factor(sp.diff(S_2, v))
    assert sp.simplify(dS_dv - sp.sqrt(A) * sp.Rational(3, 2) * (1 - c * v) / (v ** sp.Rational(5, 2))) == 0
    S_max_expr = sp.simplify(S_2.subs(v, 1 / c))
    assert sp.simplify(S_max_expr - 2 * sp.sqrt(A) * (c ** sp.Rational(3, 2))) == 0

    # d/dv K_2 = A * (-(12c^2 - 6)v + 6c) / v^3 -> max at v_K* = c / (2c^2 - 1)
    dK_dv = sp.factor(sp.diff(K_2, v))
    assert sp.simplify(dK_dv - A * 6 * (c - (2 * c ** 2 - 1) * v) / (v ** 3)) == 0
    K_max_expr = sp.simplify(K_2.subs(v, c / (2 * c ** 2 - 1)))
    expected_K_max = 3 * A * (4 * c ** 4 - 3 * c ** 2 + 1) / c
    assert sp.simplify(K_max_expr - expected_K_max) == 0

    # Solve threshold A_S*: 1/2 coth(A/4) = tanh(A/2)
    # Put t = exp(A/2) > 1, so c = (t+1)/(t-1), tanh(A/2) = (t-1)/(t+1), coth(A/4) = (sqrt(t)+1)/(sqrt(t)-1)
    # Better: put x = tanh(A/4) in (0, 1). Then tanh(A/2) = 2x/(1+x^2), and 1/2 coth(A/4) = 1/(2x).
    # 1/(2x) = 2x/(1+x^2) => 4x^2 = 1 + x^2 => 3x^2 = 1 => x = 1/sqrt(3) => exp(A/2) = (1+x)/(1-x) = 2 + sqrt(3)
    # => A_S* = 2 * ln(2 + sqrt(3))!
    x = sp.Symbol("x", positive=True)
    x_S = sp.solve(1 / (2 * x) - 2 * x / (1 + x ** 2), x)[0]
    A_S_star = sp.simplify(2 * sp.log((1 + x_S) / (1 - x_S)))
    assert sp.simplify(A_S_star - 2 * sp.log(2 + sp.sqrt(3))) == 0

    # Solve threshold A_K*: 1/2 coth(A/4) = c / (2c^2 - 1)
    # With x = tanh(A/4): c = (1+x^2)/(2x), so 2c^2 - 1 = (1 + 6x^2 + x^4)/(2x^2) - wait:
    # c / (2c^2 - 1) = (2x(1+x^2)) / (1 + 4x^2 + x^4)? Wait let SymPy compute!
    c_x = (1 + x ** 2) / (2 * x)
    vK_x = sp.simplify(c_x / (2 * c_x ** 2 - 1))
    eq_K = sp.simplify(1 / (2 * x) - vK_x)
    sol_x_K = [s for s in sp.solve(sp.fraction(eq_K)[0], x) if s.is_real and float(s.evalf()) > 0 and float(s.evalf()) < 1]
    assert len(sol_x_K) == 1
    x_K = sol_x_K[0]
    A_K_star = float(4 * sp.atanh(x_K).evalf())
    # Note x_K^2 = sqrt(2) - 1? Let's check exact polynomial!
    poly_x_K = sp.factor(sp.fraction(eq_K)[0])
    print(f"  A_S* = {float(A_S_star.evalf()):.8f} (2*ln(2+sqrt(3)))")
    print(f"  A_K* = {A_K_star:.8f} (poly factor: {poly_x_K})")

    # Construct explicit positive-rate N=2 Markov rings attaining S_max^(2)(A) and K_max^(2)(A)
    explicit_rings = []
    for A_val in [3.5, 4.0, 5.0]:
        c_val = 1.0 / np.tanh(A_val / 2.0)
        # Symmetric bond affinities a1 = a2 = A_val/2: k1+ = r*e^(A/2), k1- = r, k2+ = e^(A/2), k2- = 1
        # u2 = r*(e^A - 1) / ((r + 1)*(e^(A/2) + 1))^2
        # Let target v* = 1/c_val (for S_max) and v* = c_val/(2*c_val^2 - 1) (for K_max)
        for target_kind, v_tar in [("S_max", 1.0 / c_val), ("K_max", c_val / (2.0 * c_val ** 2 - 1.0))]:
            u2_tar = 0.5 * (c_val - v_tar)
            # r / (r+1)^2 = u2_tar * (e^(A/2) + 1)^2 / (e^A - 1) := alpha_r <= 1/4
            alpha_r = u2_tar * ((np.exp(A_val / 2.0) + 1.0) ** 2) / (np.exp(A_val) - 1.0)
            assert 0 < alpha_r < 0.25, f"Unattainable u2 at A={A_val}, {target_kind}: alpha_r={alpha_r}"
            # alpha_r * r^2 + (2*alpha_r - 1)*r + alpha_r = 0
            disc = (1.0 - 2.0 * alpha_r) ** 2 - 4.0 * alpha_r ** 2
            r_val = ((1.0 - 2.0 * alpha_r) + np.sqrt(disc)) / (2.0 * alpha_r)
            kp = np.array([r_val * np.exp(A_val / 2.0), np.exp(A_val / 2.0)])
            km = np.array([r_val, 1.0])
            rm = wz.ring_moments_from_rates(kp, km)

            if target_kind == "S_max":
                theory = float(2.0 * np.sqrt(A_val) * (c_val ** 1.5))
                env = max(wz.s_1stage(A_val), wz.s_1stage(A_val / 2.0))
                achieved = rm["S_FPT"]
            else:
                theory = float(3.0 * A_val * (4.0 * c_val ** 4 - 3.0 * c_val ** 2 + 1.0) / c_val)
                env = max(wz.k_1stage(A_val), wz.k_1stage(A_val / 2.0))
                achieved = rm["K_FPT"]

            assert abs(achieved - theory) < 1e-12, f"Mismatch {achieved} vs {theory}"
            assert achieved > env + 1e-6, f"Did not strictly beat naive env at A={A_val}, {target_kind}"
            explicit_rings.append({
                "A": A_val,
                "kind": target_kind,
                "r": float(r_val),
                "kp": kp.tolist(),
                "km": km.tolist(),
                "achieved": float(achieved),
                "theory": float(theory),
                "naive_env_max": float(env),
                "excess_over_naive": float(achieved - env),
            })

    print("  Check 6 PASSED.")
    return {
        "A_S_star": float(A_S_star.evalf()),
        "A_K_star": float(A_K_star),
        "poly_x_K": str(poly_x_K),
        "explicit_rings": explicit_rings,
        "passed": True,
    }


def check_7_N3_exact_upper_bounds() -> Dict[str, object]:
    """Check 7 (Theorems 6 & 7): Symbolic and numerical verification of exact N=3 sharp upper bounds,
    small-affinity convexity proofs, intermediate-affinity N=3 examples, and closed-form Jacobi realizations.
    """
    print("Check 7: Exact N=3 sharp upper bounds, algebraic proofs, and Jacobi-Doob rings...")
    # 1. Symbolic symmetric 3x3 periodic Jacobi matrix realizing tilde{Z}_{3,h}
    a, at, t, th = sp.symbols("a at t th", positive=True)
    b = sp.Symbol("b", real=True)
    bt = b - at + a ** 2 / at
    H = sp.Matrix([
        [b, a, at * sp.exp(-sp.I * th)],
        [a, bt, a],
        [at * sp.exp(sp.I * th), a, b],
    ])
    detH = sp.expand((t * sp.eye(3) - H).det())
    R_expr = sp.simplify(detH.subs(sp.exp(sp.I * th), sp.I).subs(sp.exp(-sp.I * th), -sp.I) / (2 * a ** 2 * at))
    rho2 = b - at
    rho1 = b + 2 * a ** 2 / (3 * at) + at / 3
    assert sp.simplify(R_expr.subs(t, rho2) - 1) == 0
    assert sp.simplify(sp.diff(R_expr, t).subs(t, rho2)) == 0
    assert sp.simplify(sp.diff(R_expr, t).subs(t, rho1)) == 0
    u = sp.Symbol("u", positive=True)
    R_rho1_u = sp.simplify(R_expr.subs(t, rho1).subs(a, sp.sqrt(u) * at))
    assert sp.simplify(-R_rho1_u - (1 + 2 * (u - 1) ** 2 * (u + 8) / (27 * u))) == 0

    # 2. Symbolic cubic upper Zolotarev parameterization in x = cosh(A/6) > 1 and q in (0, 1]
    x, q, tau, t_shift = sp.symbols("x q tau t_shift", positive=True)
    sig = sp.sqrt(x ** 2 - 1)
    c_expr = (4 * x ** 3 - 3 * x) / ((4 * x ** 2 - 1) * sig)
    w_bar = 3 * tau - 6 * (tau ** 2) * (x - 1) * (2 * x + 1) / (2 * x - 1)
    u2_expr = sig * (w_bar + tau) / 2
    u3_expr = (x ** 2 - 1) * w_bar * tau / 3
    v_expr = c_expr - 2 * u2_expr
    T3_expr = 3 * c_expr * v_expr - 1 + 6 * u3_expr
    T4_expr = 3 * c_expr * (v_expr ** 2) + (12 * (c_expr ** 2) - 6) * v_expr - 3 * c_expr + 24 * c_expr * u3_expr

    tau_u = sp.Rational(2, 3) / (2 * x + 1)
    dv_dq = sp.factor(sp.diff(v_expr, tau).subs(tau, q * tau_u) * tau_u)
    expected_dv_dq = -8 * sig * (2 * (1 - q) * (x - 1) + 1) / (3 * (2 * x - 1) * (2 * x + 1))
    assert sp.simplify(dv_dq - expected_dv_dq) == 0

    dS_num = sp.factor(sp.fraction(sp.together((2 * v_expr * sp.diff(T3_expr, tau) - 3 * T3_expr * sp.diff(v_expr, tau)).subs(tau, q * tau_u)))[0])
    dK_num = sp.factor(sp.fraction(sp.together((v_expr * sp.diff(T4_expr, tau) - 2 * T4_expr * sp.diff(v_expr, tau)).subs(tau, q * tau_u)))[0])

    PS = (
        8 * (x - 1) ** 2 * (x + 1) * (8 * x ** 3 - 6 * x - 1) * q ** 2
        - 12 * x * (x - 1) * (x + 1) * (2 * x - 1) * (4 * x ** 2 - 3) * q
        + 9
    )
    QK = -(
        (128 * x ** 9 - 192 * x ** 8 - 288 * x ** 7 + 528 * x ** 6 + 144 * x ** 5 - 480 * x ** 4 + 64 * x ** 3 + 144 * x ** 2 - 48 * x) * q ** 3
        + (-576 * x ** 9 + 576 * x ** 8 + 1440 * x ** 7 - 1440 * x ** 6 - 1188 * x ** 5 + 1188 * x ** 4 + 288 * x ** 3 - 288 * x ** 2 + 36 * x - 36) * q ** 2
        + (576 * x ** 9 - 288 * x ** 8 - 1440 * x ** 7 + 720 * x ** 6 + 1188 * x ** 5 - 594 * x ** 4 - 252 * x ** 3 + 126 * x ** 2 - 72 * x + 36) * q
        + (-108 * x ** 3 + 81 * x)
    )
    # Verify exact factorization: dS/dq = (+) * PS and dK/dq = (+) * QK (since (2qx-2q-2x+1) = -(2(1-q)(x-1)+1) < 0)
    fac_pos = 2 * (1 - q) * (x - 1) + 1
    assert sp.simplify(dS_num - 12 * (2 * x - 1) * (2 * x + 1) ** 2 * fac_pos * PS) == 0
    assert sp.simplify(dK_num - 16 * (2 * x - 1) ** 2 * (2 * x + 1) ** 2 * fac_pos * QK) == 0

    # Verify bifurcation polynomials at q=1
    assert sp.simplify(PS.subs(q, 1) + (2 * x - 1) * (2 * x + 1) ** 2 * (4 * x ** 3 - 6 * x + 1)) == 0
    assert sp.simplify(QK.subs(q, 1) + x * (2 * x - 1) * (2 * x + 1) ** 3 * (8 * x ** 4 - 2 * x ** 3 - 16 * x ** 2 + 6 * x + 3)) == 0

    # Verify strict convexity of QK in q on [0, 1] for ALL x > 1 (all coefficients in t = x - 1 > 0 positive)
    ddQK_0 = sp.factor(sp.diff(QK, q, 2).subs(q, 0))
    ddQK_1 = sp.factor(sp.diff(QK, q, 2).subs(q, 1))
    assert sp.simplify(ddQK_0 - 72 * (x - 1) ** 2 * (x + 1) * ((4 * x ** 3 - 3 * x) ** 2 + 1)) == 0
    p_conv = sp.Poly(sp.expand((ddQK_1 / (24 * (x - 1) ** 2 * (x + 1) * (2 * x + 1))).subs(x, 1 + t_shift)), t_shift)
    assert all(float(c_coeff) > 0 for c_coeff in p_conv.all_coeffs())

    xS3 = float(max(sp.re(r) for r in sp.Poly(4 * x ** 3 - 6 * x + 1, x).nroots() if abs(sp.im(r)) < 1e-10 and sp.re(r) > 1))
    xK3 = float(max(sp.re(r) for r in sp.Poly(8 * x ** 4 - 2 * x ** 3 - 16 * x ** 2 + 6 * x + 3, x).nroots() if abs(sp.im(r)) < 1e-10 and sp.re(r) > 1))
    A_S3_star = float(6.0 * np.arccosh(xS3))
    A_K3_star = float(6.0 * np.arccosh(xK3))

    # Verify intermediate-affinity N=3 examples A1 = 6*acosh(1.10) and A2 = 6*acosh(1.14)
    def eval_cubic_branch(A_val: float, q_grid: np.ndarray):
        xv = np.cosh(A_val / 6.0)
        s_val = np.sinh(A_val / 2.0)
        c_val = 1.0 / np.tanh(A_val / 2.0)
        t4 = np.tanh(A_val / 4.0)
        z_u = np.sinh(A_val / 6.0) / (3.0 * (xv + 0.5))
        zs = q_grid * z_u
        ws = 3.0 * zs - 6.0 * (zs ** 2) * t4
        u2s = 0.5 * (ws + zs)
        u3s = ws * zs / 3.0
        vs = c_val - 2.0 * u2s
        Ss = np.sqrt(A_val) * (3.0 * c_val * vs - 1.0 + 6.0 * u3s) / (vs ** 1.5)
        Ks = A_val * (3.0 * c_val * (vs ** 2) + (12.0 * (c_val ** 2) - 6.0) * vs - 3.0 * c_val + 24.0 * c_val * u3s) / (vs ** 2)
        g1s = -(np.cosh(A_val / 2.0) - s_val / (2.0 * ws) + s_val * zs / (6.0 * (ws ** 2)))
        return Ss, Ks, g1s

    q_grid = np.linspace(1e-5, 1.0, 5000)
    A_rev_S = float(6.0 * np.arccosh(1.10))
    A_rev_K = float(6.0 * np.arccosh(1.14))
    Ss_rev, _, _ = eval_cubic_branch(A_rev_S, q_grid)
    _, Ks_rev, _ = eval_cubic_branch(A_rev_K, q_grid)
    assert abs(float(np.max(Ss_rev)) - wz.s_1stage(A_rev_S / 3.0)) < 1e-12
    assert abs(float(np.max(Ks_rev)) - wz.k_1stage(A_rev_K / 3.0)) < 1e-12

    # 3. Explicit positive-rate 3-state Markov rings attaining S_max^(3)(A) and K_max^(3)(A)
    explicit_N3_rings = []
    for A_val in [3.15, 3.6, 4.0, 5.0]:
        xv = np.cosh(A_val / 6.0)
        A2_c = 8.0 * ((xv - 1.0) ** 2) * (xv + 1.0) * (8.0 * xv ** 3 - 6.0 * xv - 1.0)
        A1_c = -12.0 * xv * (xv - 1.0) * (xv + 1.0) * (2.0 * xv - 1.0) * (4.0 * xv ** 2 - 3.0)
        q_S_star = 1.0 if A_val <= A_S3_star else (-A1_c - np.sqrt(A1_c ** 2 - 36.0 * A2_c)) / (2.0 * A2_c)

        # Unique root q_K_star in (0, 1) when A_val > A_K3_star, else boundary q=1 (uniform 3-ring)
        if A_val <= A_K3_star:
            q_K_star = 1.0
        else:
            f_QK = sp.lambdify(q, QK.subs(x, xv), "numpy")
            q_K_star = float(brentq(f_QK, 1e-6, 1.0 - 1e-10))

        for kind, q_star in [("S_max", q_S_star), ("K_max", q_K_star)]:
            S_arr, K_arr, g1_arr = eval_cubic_branch(A_val, np.array([q_star]))
            h_val = float(g1_arr[0])
            theory = float(S_arr[0] if kind == "S_max" else K_arr[0])
            # Solve 2*(u-1)^2*(u+8)/(27*u) = h_val - 1 for u >= 1
            if h_val <= 1.0 + 1e-12:
                u_val = 1.0
                h_val = 1.0
            else:
                u_val = float(brentq(lambda uv: 2.0 * ((uv - 1.0) ** 2) * (uv + 8.0) / (27.0 * uv) - (h_val - 1.0), 1.0, 1e6))
            at_val = 1.0
            a_val = np.sqrt(u_val) * at_val
            y_min = (a_val ** 2 + at_val ** 2) / at_val
            y_sol = float(
                brentq(
                    lambda yv: ((at_val + yv) ** 2) * (at_val * yv - a_val ** 2 - at_val ** 2) / (2.0 * (a_val ** 2) * (at_val ** 2))
                    - (np.cosh(A_val / 2.0) - 1.0),
                    y_min,
                    y_min + 1e4,
                )
            )
            b_val = -y_sol
            bt_val = b_val - at_val + (a_val ** 2) / at_val
            M = np.array([
                [b_val, a_val, at_val * np.exp(A_val / 2.0)],
                [a_val, bt_val, a_val],
                [at_val * np.exp(-A_val / 2.0), a_val, b_val],
            ], dtype=np.float64)
            evals, evecs = np.linalg.eig(M.T)
            idx0 = int(np.argmin(np.abs(evals)))
            d_vec = np.real(evecs[:, idx0])
            if d_vec[0] < 0:
                d_vec = -d_vec
            assert np.all(d_vec > 0) and abs(evals[idx0]) < 1e-11
            L0 = np.diag(d_vec) @ M @ np.diag(1.0 / d_vec)
            kp = np.array([L0[1, 0], L0[2, 1], L0[0, 2]])
            km = np.array([L0[0, 1], L0[1, 2], L0[2, 0]])
            rm = wz.ring_moments_from_rates(kp, km)
            achieved = float(rm["S_FPT"] if kind == "S_max" else rm["K_FPT"])
            env3 = max((wz.s_1stage(A_val / n) if kind == "S_max" else wz.k_1stage(A_val / n)) for n in [1, 2, 3])
            assert abs(achieved - theory) < 1e-11, f"N=3 realization mismatch {achieved} vs {theory}"
            if (kind == "S_max" and A_val > A_S3_star) or (kind == "K_max" and A_val > A_K3_star):
                assert achieved > env3 + 1e-6, f"N=3 did not beat env3 at A={A_val}, {kind}"
            explicit_N3_rings.append({
                "A": A_val,
                "kind": kind,
                "q_star": float(q_star),
                "h": h_val,
                "kp": kp.tolist(),
                "km": km.tolist(),
                "achieved": achieved,
                "theory": theory,
                "env3_max": float(env3),
                "excess_over_env3": float(achieved - env3),
            })

    print(f"  Check 7 PASSED. A_S^(3)*={A_S3_star:.8f}, A_K^(3)*={A_K3_star:.8f}.")
    return {
        "x_S3": xS3,
        "x_K3": xK3,
        "A_S3_star": A_S3_star,
        "A_K3_star": A_K3_star,
        "N3_S_at_6acosh110": float(np.max(Ss_rev)),
        "N3_K_at_6acosh114": float(np.max(Ks_rev)),
        "explicit_N3_rings": explicit_N3_rings,
        "passed": True,
    }


def check_8_general_N_upper_and_realizability() -> Dict[str, object]:
    """Check 8 (Theorem 6 & Theorem 8): Unimodality of s(a), k(a), general-N exact bifurcation
    equations A_S^(N)*, A_K^(N)*, strict exceedance above A*(N), and N=4,5,6 Jacobi-Doob realizations.
    """
    print("Check 8: General-N bifurcation thresholds, unimodality, and N=4..6 Jacobi-Doob rings...")
    # 1. Symbolic unimodality derivatives for s(2u) and k(2u)
    C = sp.Symbol("C", positive=True)
    gS_C = C * (3 * C ** 2 - 1) / (3 * (C ** 4 - 1))
    dgS_C = sp.factor((1 - C ** 2) * sp.diff(gS_C, C) - 1)
    assert sp.simplify(dgS_C + 2 * (3 * C ** 4 - 6 * C ** 2 - 1) / (3 * (C - 1) * (C + 1) * (C ** 2 + 1) ** 2)) == 0
    gK_C = C * (5 * C ** 2 - 3) / ((C ** 2 - 1) * (5 * C ** 2 + 3))
    dgK_C = sp.factor((1 - C ** 2) * sp.diff(gK_C, C) - 1)
    assert sp.simplify(dgK_C + 8 * C ** 2 * (5 * C ** 2 - 9) / ((C - 1) * (C + 1) * (5 * C ** 2 + 3) ** 2)) == 0

    # 1b. Symbolic endpoint slopes dS/dv|_{v=c-} and dK/dv|_{v=c-}
    A_s, c_s, v_s = sp.symbols("A_s c_s v_s", positive=True)
    S_end = sp.sqrt(A_s) * (3 * c_s * v_s - 1) / (v_s ** sp.Rational(3, 2))
    K_end = A_s * (3 * c_s * (v_s ** 2) + (12 * (c_s ** 2) - 6) * v_s - 3 * c_s) / (v_s ** 2)
    assert sp.simplify(sp.diff(S_end, v_s).subs(v_s, c_s) + 3 * sp.sqrt(A_s) * (c_s ** 2 - 1) / (2 * (c_s ** sp.Rational(5, 2)))) == 0
    assert sp.simplify(sp.diff(K_end, v_s).subs(v_s, c_s) + 12 * A_s * (c_s ** 2 - 1) / (c_s ** 2)) == 0

    # 2. Symbolic general-N kurtosis bifurcation polynomial
    x, mu, t_s = sp.symbols("x mu t_s", real=True)
    ca = x / sp.sqrt(x ** 2 - 1)
    sr1 = sp.sqrt(x ** 2 - 1) / (x - mu)
    expr_K = sp.simplify(ca * (6 * (3 * ca ** 2 - 1) + 12 * sr1 * (ca + sr1)) - 2 * (15 * ca ** 3 - 9 * ca))
    num_K = sp.factor(sp.fraction(sp.together(expr_K))[0])
    pK_expected = 12 * x * (2 * x ** 4 - mu * x ** 3 - 4 * x ** 2 + 3 * mu * x + 1 - mu ** 2)
    assert sp.simplify(num_K - pK_expected) == 0

    pS_t = sp.expand((2 * x ** 3 - 3 * x + mu).subs(x, 1 + t_s))
    assert sp.simplify(pS_t - (2 * t_s ** 3 + 6 * t_s ** 2 + 3 * t_s - (1 - mu))) == 0
    pK_t = sp.expand((2 * x ** 4 - mu * x ** 3 - 4 * x ** 2 + 3 * mu * x + 1 - mu ** 2).subs(x, 1 + t_s))
    assert sp.simplify(pK_t - (2 * t_s ** 4 + (8 - mu) * t_s ** 3 + (8 - 3 * mu) * t_s ** 2 - (1 - mu) ** 2)) == 0

    # 2b. Analytic monotonicity proof identities for A_S^(N)* and A_K^(N)*
    xp = sp.Symbol("xp", positive=True)
    wp = sp.Symbol("wp", positive=True)
    muS_x = 3 * xp - 2 * xp ** 3
    denS_w = sp.simplify(((1 - muS_x ** 2) / (xp ** 2 - 1)).subs(xp ** 2, wp + 1))
    assert sp.simplify(denS_w - (3 - 4 * wp ** 2)) == 0
    assert sp.simplify((-sp.diff(muS_x, xp)).subs(xp ** 2, wp + 1) - 3 * (2 * wp + 1)) == 0

    muK_x = (-xp * (xp ** 2 - 3) - (xp ** 2 - 1) * sp.sqrt(xp ** 2 + 4)) / 2
    assert sp.simplify(2 * xp ** 4 - muK_x * xp ** 3 - 4 * xp ** 2 + 3 * muK_x * xp + 1 - muK_x ** 2) == 0
    neg_dmuK = sp.simplify(-sp.diff(muK_x, xp))
    assert sp.simplify(neg_dmuK - ((3 * xp ** 3 + 7 * xp) / sp.sqrt(xp ** 2 + 4) + 3 * (xp ** 2 - 1)) / 2) == 0
    assert sp.simplify(sp.diff((3 * xp ** 3 + 7 * xp) / sp.sqrt(xp ** 2 + 4), xp) - (6 * xp ** 4 + 36 * xp ** 2 + 28) / ((xp ** 2 + 4) ** sp.Rational(3, 2))) == 0
    denK_w = sp.Rational(1, 2) * ((2 - wp) * sp.sqrt((wp + 1) * (wp + 5)) - wp * (wp + 1))
    assert sp.simplify(sp.powdenest((1 - muK_x ** 2) / (xp ** 2 - 1) - denK_w.subs(wp, xp ** 2 - 1), force=True)) == 0
    assert sp.simplify(sp.together(sp.diff(denK_w, wp) - sp.Rational(1, 2) * ((1 - 7 * wp - 2 * wp ** 2) / sp.sqrt((wp + 1) * (wp + 5)) - (2 * wp + 1)))) == 0

    # 3. Numerical verification of A_S^(N)*, A_K^(N)* for N = 2..8 and strict exceedance above A*(N)
    thresholds = []
    for N in range(2, 9):
        mu_val = float(np.cos(np.pi / N))
        xS = float(brentq(lambda xv: 2.0 * xv ** 3 - 3.0 * xv + mu_val, 1.0, 2.0))
        xK = float(brentq(lambda xv: 2.0 * xv ** 4 - mu_val * xv ** 3 - 4.0 * xv ** 2 + 3.0 * mu_val * xv + 1.0 - mu_val ** 2, 1.0, 2.0))
        AS = float(2.0 * N * np.arccosh(xS))
        AK = float(2.0 * N * np.arccosh(xK))

        # Finite-difference check along tilde{Z}_{N,h} near h=1
        c_S = wz.solve_zolotarev_upper_curve(N, AS, [1.0, 1.0 + 1e-5])
        dS_fd = (c_S[1]["S_FPT"] - c_S[0]["S_FPT"]) / (c_S[1]["T2"] - c_S[0]["T2"])
        c_K = wz.solve_zolotarev_upper_curve(N, AK, [1.0, 1.0 + 1e-5])
        dK_fd = (c_K[1]["K_FPT"] - c_K[0]["K_FPT"]) / (c_K[1]["T2"] - c_K[0]["T2"])
        assert abs(dS_fd) < 1e-4, f"dS/dv not zero at AS* for N={N}: {dS_fd}"
        assert abs(dK_fd) < 1e-3, f"dK/dv not zero at AK* for N={N}: {dK_fd}"

        # Strict exceedance at A*(N) + 0.05
        c_S_hi = wz.solve_zolotarev_upper_curve(N, AS + 0.05, [1.0, 1.01, 1.05, 1.2, 2.0])
        c_K_hi = wz.solve_zolotarev_upper_curve(N, AK + 0.05, [1.0, 1.01, 1.05, 1.2, 2.0])
        ex_S = max(p["S_FPT"] for p in c_S_hi) - max(wz.s_1stage((AS + 0.05) / n) for n in range(1, N + 1))
        ex_K = max(p["K_FPT"] for p in c_K_hi) - max(wz.k_1stage((AK + 0.05) / n) for n in range(1, N + 1))
        assert ex_S > 1e-4 and ex_K > 1e-3, f"Strict exceedance failed N={N}: {ex_S}, {ex_K}"

        thresholds.append({
            "N": N,
            "A_S_star": AS,
            "A_K_star": AK,
            "excess_S_at_plus_005": float(ex_S),
            "excess_K_at_plus_005": float(ex_K),
        })

    # 4. Periodic Jacobi + Perron-Frobenius Doob transform realizations for N in {4, 5, 6}
    from scipy.optimize import least_squares
    realizations = []
    for N, A_val, h_val in [(4, 4.0, 5.0), (5, 4.5, 5.0), (6, 5.0, 8.0)]:
        pt = wz.solve_zolotarev_upper_curve(N, A_val, [1.0, 1.0 + 0.1 * (h_val - 1.0), h_val])[-1]
        rhos = pt["rhos"]
        alpha = pt["alpha"]
        cN = alpha * float(np.prod(-1.0 / rhos)) / N
        scale = (2.0 * cN) ** (1.0 / N)
        dP = N * np.poly(rhos * scale)
        P_tar = np.polyint(dP)
        P_tar[-1] = 2.0 * np.cosh(A_val / 2.0)

        def jacobi_charpoly_pi2(xv: np.ndarray) -> np.ndarray:
            a_vec = np.exp(xv[: N - 1])
            a_vec = np.append(a_vec, 1.0 / np.prod(a_vec))
            b_vec = xv[N - 1 :]
            H_mat = (
                np.diag(b_vec.astype(np.complex128))
                + np.diag(a_vec[:-1].astype(np.complex128), 1)
                + np.diag(a_vec[:-1].astype(np.complex128), -1)
            )
            H_mat[0, -1] = 1j * a_vec[-1]
            H_mat[-1, 0] = -1j * a_vec[-1]
            return np.real(np.poly(H_mat))

        rng = np.random.default_rng(42 + N)
        best_err = 1e9
        best_x = None
        for _ in range(15):
            x0 = rng.normal(0.0, 0.3, 2 * N - 1)
            x0[N - 1 :] = -2.0 + rng.normal(0.0, 0.3, N)
            sol = least_squares(lambda xv: jacobi_charpoly_pi2(xv) - P_tar, x0, ftol=1e-15, xtol=1e-15, gtol=1e-15)
            err = float(np.max(np.abs(sol.fun)))
            if err < best_err:
                best_err = err
                best_x = sol.x
                if err < 1e-12:
                    break

        assert best_err < 1e-11, f"Jacobi inverse failed N={N}: {best_err}"
        a_vec = np.exp(best_x[: N - 1])
        a_vec = np.append(a_vec, 1.0 / np.prod(a_vec))
        b_vec = best_x[N - 1 :]
        M_mat = np.diag(b_vec) + np.diag(a_vec[:-1], 1) + np.diag(a_vec[:-1], -1)
        M_mat[0, -1] = a_vec[-1] * np.exp(A_val / 2.0)
        M_mat[-1, 0] = a_vec[-1] * np.exp(-A_val / 2.0)
        evals, evecs = np.linalg.eig(M_mat.T)
        idx0 = int(np.argmin(np.abs(evals)))
        d_vec = np.real(evecs[:, idx0])
        if d_vec[0] < 0:
            d_vec = -d_vec
        assert np.all(d_vec > 0) and abs(evals[idx0]) < 1e-11
        L0 = np.diag(d_vec) @ M_mat @ np.diag(1.0 / d_vec)
        kp = np.array([L0[(i + 1) % N, i] for i in range(N)])
        km = np.array([L0[i, (i + 1) % N] for i in range(N)])
        assert np.min(kp) > 0 and np.min(km) > 0
        rm = wz.ring_moments_from_rates(kp, km)
        s_err = abs(float(rm["S_FPT"]) - float(pt["S_FPT"]))
        k_err = abs(float(rm["K_FPT"]) - float(pt["K_FPT"]))
        assert s_err < 1e-11 and k_err < 1e-11, f"Moment mismatch N={N}: {s_err}, {k_err}"
        realizations.append({
            "N": N,
            "A": A_val,
            "h": h_val,
            "poly_err": best_err,
            "S_err": s_err,
            "K_err": k_err,
            "min_kp": float(np.min(kp)),
            "min_km": float(np.min(km)),
        })

    print("  Check 8 PASSED.")
    return {
        "thresholds": thresholds,
        "A_S_inf": float(2.0 * np.pi / np.sqrt(3.0)),
        "A_K_inf": float(2.0 * np.pi / (5.0 ** 0.25)),
        "jacobi_doob_realizations": realizations,
        "passed": True,
    }


def _find_upper_four_band_edges(rhos: np.ndarray, alpha: float, A: float) -> Tuple[float, float, float, float]:
    """Find the 4 simple roots e_1 > e_2 > rho_1 > e_3 > e_4 of tilde{Z}_{N,h}(t)^2 - 1 = 0
    for N >= 3, h > 1, returning positive magnitudes lambda_k = -e_k > 0.
    """
    N = len(rhos) + 1

    def bisect(fn, lo: float, hi: float) -> float:
        flo = fn(lo)
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            fmid = fn(mid)
            if fmid == 0.0:
                return mid
            if (flo <= 0.0 and fmid <= 0.0) or (flo >= 0.0 and fmid >= 0.0):
                lo, flo = mid, fmid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def fR(t_val: float) -> float:
        return wz.eval_R_at_t(rhos, alpha, A, t_val)

    e1 = bisect(lambda t_val: fR(t_val) - 1.0, float(rhos[0]), 0.0)
    e2 = bisect(lambda t_val: fR(t_val) + 1.0, float(rhos[0]), e1)
    e3 = bisect(lambda t_val: fR(t_val) + 1.0, float(rhos[1]), float(rhos[0]))
    sgnN = (-1.0) ** N
    step = abs(float(rhos[-1]))
    lo4 = float(rhos[-1]) - step
    while sgnN * fR(lo4) < 1.0:
        step *= 2.0
        lo4 = float(rhos[-1]) - step
    e4 = bisect(lambda t_val: sgnN * fR(t_val) - 1.0, lo4, float(rhos[-1]))
    return -e1, -e2, -e3, -e4


def check_9_general_N_upper_quasiconcavity() -> Dict[str, object]:
    """Check 9 (Theorem 8 / General-N Upper Quasiconcavity): Symbolic and numerical verification
    of the universal 4-band-edge proof that S_FPT and K_FPT are strictly quasiconcave along
    tilde{Z}_{N,h} for all N >= 3 and A > 0.
    """
    print("Check 9: General-N upper quasiconcavity along tilde{Z}_{N,h} (symbolic & N=4,5,6,8,12)...")
    # 1. Symbolic checks (zero residual)
    u, s, r1, P1, P2, P3 = sp.symbols("u s r1 P1 P2 P3", positive=True)
    a1 = P1 / 2
    a2 = P2 / 4 + P1 ** 2 / 8
    a3 = P3 / 6 + P1 * P2 / 8 + P1 ** 3 / 48
    gp = (1 - s * r1 * u) * (1 + a1 * (s * u) + a2 * (s * u) ** 2 + a3 * (s * u) ** 3)
    poly_gp = sp.Poly(sp.expand(gp), u)
    v_e = poly_gp.nth(1)
    T3_e = 2 * poly_gp.nth(2)
    T4_e = 6 * poly_gp.nth(3)
    T3p_e = 3 * s * a1
    T4p_e = 12 * (s ** 2) * a2
    assert sp.simplify(6 * T3_e + 12 * s * r1 * (v_e + s * r1) - T4p_e) == 0
    assert sp.simplify(2 * v_e * T3p_e - 3 * T3_e - sp.Rational(3, 4) * (s ** 2) * (P1 ** 2 - 2 * P2)) == 0
    assert sp.simplify(v_e * T4p_e - 2 * T4_e - sp.Rational(1, 2) * (s ** 3) * (P1 ** 3 - 4 * P3)) == 0

    D1 = sp.Symbol("D1")
    D2 = P1 + r1 * D1
    D3 = P2 + r1 * P1 + (r1 ** 2) * D1
    assert sp.simplify((P2 * D1 - P1 * D2).subs(P2, P1 ** 2 / 2) - P1 * (P1 - 2 * r1) / 2 * (D1 - 2 * P1 / (P1 - 2 * r1))) == 0
    assert sp.simplify((P3 * D1 - P1 * D3).subs(P3, P1 ** 3 / 4) - P1 * (P1 ** 2 - 4 * r1 ** 2) / 4 * (D1 - 4 * (P2 + r1 * P1) / (P1 ** 2 - 4 * r1 ** 2))) == 0

    t1, t2, t3, t4, u_var = sp.symbols("t1 t2 t3 t4 u_var", positive=True)
    inv_lhs = (t1 - t2 * t3 / u_var) * (t2 * t3 / u_var - t4) - (t1 - u_var) * (u_var - t4)
    inv_rhs = (u_var ** 2 - t2 * t3) * (u_var ** 2 - (t1 + t4) * u_var + t2 * t3) / (u_var ** 2)
    assert sp.simplify(inv_lhs - inv_rhs) == 0
    rg_sym = sp.sqrt(t2 * t3)
    Iu = (t2 * t3) / u_var
    f_u = 1 / rg_sym - 1 / u_var
    assert sp.simplify((t2 - Iu) * (Iu - t3) - (rg_sym ** 2 / u_var ** 2) * (t2 - u_var) * (u_var - t3)) == 0
    assert sp.simplify(f_u.subs(u_var, Iu) * (rg_sym / u_var) + f_u) == 0

    r_sym = sp.Symbol("r_sym", positive=True)
    rhsK = 4 * (P2 + r_sym * P1) / (P1 ** 2 - 4 * (r_sym ** 2))
    assert sp.simplify(sp.diff(rhsK, r_sym) - 4 * (P1 ** 3 + 8 * r_sym * P2 + 4 * (r_sym ** 2) * P1) / ((P1 ** 2 - 4 * (r_sym ** 2)) ** 2)) == 0

    P1_4 = t1 + t2 + t3 + t4
    P2_4 = t1 ** 2 + t2 ** 2 + t3 ** 2 + t4 ** 2
    P3_4 = t1 ** 3 + t2 ** 3 + t3 ** 3 + t4 ** 3
    e3_4 = t1 * t2 * t3 + t1 * t2 * t4 + t1 * t3 * t4 + t2 * t3 * t4
    assert sp.simplify(4 * P3_4 - P1_4 ** 3 + 3 * P1_4 * (P1_4 ** 2 - 2 * P2_4) - 12 * e3_4) == 0

    rg, d, b, c_sh = sp.symbols("rg d b c_sh", positive=True)
    s0_e = 2 * rg + d + t4
    t1_e = s0_e + b
    P1_e = t1_e + s0_e
    e3_e = (rg ** 2) * (t1_e + t4) + t1_e * t4 * (2 * rg + d)
    P2_e = (P1_e ** 2 - 4 * e3_e / P1_e) / 2
    rhsK_rg = 4 * (P2_e + rg * P1_e) / (P1_e ** 2 - 4 * (rg ** 2))
    num_K, den_K = sp.fraction(sp.together(rhsK_rg - (2 + rg / (t1_e - rg))))
    expected_num_K = (
        3 * rg * (b ** 3)
        + 2 * (d * (7 * rg - 4 * t4) + rg * (12 * rg - t4)) * (b ** 2)
        + 4 * (
            (d ** 2) * (5 * rg - 4 * t4)
            + d * (18 * (rg ** 2) - 4 * rg * t4 - 4 * (t4 ** 2))
            + rg * (17 * (rg ** 2) + 4 * rg * t4 - 3 * (t4 ** 2))
        ) * b
        + 8 * (d + rg + t4) * (
            (d ** 2) * (rg - t4)
            + d * (4 * (rg ** 2) - 2 * rg * t4 - (t4 ** 2))
            + rg * (4 * (rg ** 2) - rg * t4 - (t4 ** 2))
        )
    )
    assert sp.simplify(num_K - expected_num_K) == 0
    assert sp.simplify(den_K - P1_e * (P1_e ** 2 - 4 * (rg ** 2)) * (t1_e - rg)) == 0
    poly_pos = sp.Poly(sp.expand(expected_num_K.subs(rg, t4 + c_sh)), c_sh, t4, d, b)
    coeffs_pos = [int(co) for co in poly_pos.coeffs()]
    assert len(coeffs_pos) == 29 and min(coeffs_pos) == 3 and max(coeffs_pos) == 248

    # 2. Numerical checks along tilde{Z}_{N,h} for N in {4, 5, 6, 8, 12}
    max_ode_rel_err = 0.0
    max_dS_rel_err = 0.0
    max_dK_rel_err = 0.0
    max_smallA_excess_S = -1e9
    max_smallA_excess_K = -1e9
    max_crit_ratio_S = -1e9
    max_crit_ratio_K = -1e9

    for N in [4, 5, 6, 8, 12]:
        # 2a. ODE & derivative checks at A = 4.0, h = 3.0
        A_ode = 4.0
        sA = float(np.sinh(A_ode / 2.0))
        h_ode = 3.0
        dh = 1e-4
        pts = wz.solve_zolotarev_upper_curve(N, A_ode, [1.0, 1.5, h_ode - dh, h_ode, h_ode + dh])
        p0, p1, p2 = pts[-3], pts[-2], pts[-1]

        def _tk_r1(pt):
            lams = np.array(_find_upper_four_band_edges(pt["rhos"], pt["alpha"], A_ode))
            return 1.0 / (pt["alpha"] * lams), 1.0 / (pt["alpha"] * abs(float(pt["rhos"][0])))

        t0_v, _ = _tk_r1(p0)
        t1_v, r1_v = _tk_r1(p1)
        t2_v, _ = _tk_r1(p2)
        dt_fd = (t2_v - t0_v) / (p2["T2"] - p0["T2"])
        dt_ex = (1.0 / (2.0 * sA)) * t1_v / (t1_v - r1_v)
        max_ode_rel_err = max(max_ode_rel_err, float(np.max(np.abs(dt_fd - dt_ex) / np.abs(dt_ex))))

        P1_v, P2_v, P3_v = float(np.sum(t1_v)), float(np.sum(t1_v ** 2)), float(np.sum(t1_v ** 3))
        dS_fd = (p2["S_FPT"] - p0["S_FPT"]) / (p2["T2"] - p0["T2"])
        dK_fd = (p2["K_FPT"] - p0["K_FPT"]) / (p2["T2"] - p0["T2"])
        dS_ex = np.sqrt(A_ode) * (3.0 / 8.0) * (sA ** 2) * (P1_v ** 2 - 2.0 * P2_v) / (p1["T2"] ** 2.5)
        dK_ex = A_ode * 0.5 * (sA ** 3) * (P1_v ** 3 - 4.0 * P3_v) / (p1["T2"] ** 3)
        max_dS_rel_err = max(max_dS_rel_err, abs(dS_fd - dS_ex) / max(1e-8, abs(dS_ex)))
        max_dK_rel_err = max(max_dK_rel_err, abs(dK_fd - dK_ex) / max(1e-8, abs(dK_ex)))
        assert max_ode_rel_err < 1e-5 and max_dS_rel_err < 1e-5 and max_dK_rel_err < 1e-5

        # 2b. Global optimality of uniform N-ring for A <= A*(N)
        mu_v = float(np.cos(np.pi / N))
        xS = float(brentq(lambda xv: 2.0 * xv ** 3 - 3.0 * xv + mu_v, 1.0, 2.0))
        xK = float(brentq(lambda xv: 2.0 * xv ** 4 - mu_v * xv ** 3 - 4.0 * xv ** 2 + 3.0 * mu_v * xv + 1.0 - mu_v ** 2, 1.0, 2.0))
        AS = float(2.0 * N * np.arccosh(xS))
        AK = float(2.0 * N * np.arccosh(xK))

        h_sweep = np.concatenate([[1.0], 1.0 + np.geomspace(1e-5, 1e4, 60)])
        for A_val in [0.5, 2.0, AS]:
            c_up = wz.solve_zolotarev_upper_curve(N, A_val, h_sweep)
            exS = max(p["S_FPT"] for p in c_up) - wz.s_1stage(A_val / N)
            max_smallA_excess_S = max(max_smallA_excess_S, exS)
            assert exS < 1e-11, f"Small-A S violation N={N}, A={A_val}: {exS}"
        for A_val in [0.5, 2.0, AK]:
            c_up = wz.solve_zolotarev_upper_curve(N, A_val, h_sweep)
            exK = max(p["K_FPT"] for p in c_up) - wz.k_1stage(A_val / N)
            max_smallA_excess_K = max(max_smallA_excess_K, exK)
            assert exK < 1e-10, f"Small-A K violation N={N}, A={A_val}: {exK}"

        # 2c. Stationary point uniqueness & D1(r1) < rhs(r1) at A = 5.0
        A_hi = 5.0
        s_hi = float(np.sinh(A_hi / 2.0))

        def _psi_SK(h_val: float):
            pt = wz.solve_zolotarev_upper_curve(N, A_hi, np.concatenate([[1.0], np.geomspace(1.0001, h_val, 8)] if h_val > 1.05 else [1.0, h_val]))[-1]
            r_norm = 1.0 / (pt["alpha"] * np.abs(pt["rhos"]))
            xi = s_hi * float(r_norm[0])
            v = float(pt["T2"])
            a1_v = v / xi + 1.0
            a2_v = float(pt["T3"]) / (2.0 * xi ** 2) + a1_v
            a3_v = float(pt["T4"]) / (6.0 * xi ** 3) + a2_v
            P1_n = 2.0 * a1_v
            P2_n = 4.0 * a2_v - 0.5 * P1_n ** 2
            P3_n = 6.0 * (a3_v - 0.125 * P1_n * P2_n - (P1_n ** 3) / 48.0)
            return P1_n ** 2 - 2.0 * P2_n, P1_n ** 3 - 4.0 * P3_n

        # Bracket stationary point in h along log-grid
        hs_hi = 1.0 + np.geomspace(1e-3, 1e4, 40)
        c_hi = wz.solve_zolotarev_upper_curve(N, A_hi, np.concatenate([[1.0], hs_hi]))
        psiS_vals, psiK_vals = [], []
        for pt in c_hi:
            rn = 1.0 / (pt["alpha"] * np.abs(pt["rhos"]))
            xi = s_hi * float(rn[0])
            a1_v = float(pt["T2"]) / xi + 1.0
            a2_v = float(pt["T3"]) / (2.0 * xi ** 2) + a1_v
            a3_v = float(pt["T4"]) / (6.0 * xi ** 3) + a2_v
            P1_n = 2.0 * a1_v
            P2_n = 4.0 * a2_v - 0.5 * P1_n ** 2
            P3_n = 6.0 * (a3_v - 0.125 * P1_n * P2_n - (P1_n ** 3) / 48.0)
            psiS_vals.append(P1_n ** 2 - 2.0 * P2_n)
            psiK_vals.append(P1_n ** 3 - 4.0 * P3_n)

        # Verify single sign change from + to -
        sign_changes_S = [i for i in range(len(psiS_vals) - 1) if psiS_vals[i] > 0 and psiS_vals[i + 1] < 0]
        sign_changes_K = [i for i in range(len(psiK_vals) - 1) if psiK_vals[i] > 0 and psiK_vals[i + 1] < 0]
        assert len(sign_changes_S) == 1 and len(sign_changes_K) == 1

        iS = sign_changes_S[0]
        hS_star = float(brentq(lambda hv: _psi_SK(hv)[0], c_hi[iS]["h"], c_hi[iS + 1]["h"], xtol=1e-8))
        pt_S = wz.solve_zolotarev_upper_curve(N, A_hi, np.concatenate([[1.0], np.geomspace(1.0001, hS_star, 12)]))[-1]
        lams_S = np.array(_find_upper_four_band_edges(pt_S["rhos"], pt_S["alpha"], A_hi))
        tk_S = 1.0 / (pt_S["alpha"] * lams_S)
        r1_S = 1.0 / (pt_S["alpha"] * abs(float(pt_S["rhos"][0])))
        assert r1_S < np.sqrt(tk_S[1] * tk_S[2])
        P1_S = float(np.sum(tk_S))
        D1_S = float(np.sum(tk_S / (tk_S - r1_S)))
        rhs_S = 2.0 * P1_S / (P1_S - 2.0 * r1_S)
        assert D1_S < rhs_S
        max_crit_ratio_S = max(max_crit_ratio_S, D1_S / rhs_S)

        iK = sign_changes_K[0]
        hK_star = float(brentq(lambda hv: _psi_SK(hv)[1], c_hi[iK]["h"], c_hi[iK + 1]["h"], xtol=1e-8))
        pt_K = wz.solve_zolotarev_upper_curve(N, A_hi, np.concatenate([[1.0], np.geomspace(1.0001, hK_star, 12)]))[-1]
        lams_K = np.array(_find_upper_four_band_edges(pt_K["rhos"], pt_K["alpha"], A_hi))
        tk_K = 1.0 / (pt_K["alpha"] * lams_K)
        r1_K = 1.0 / (pt_K["alpha"] * abs(float(pt_K["rhos"][0])))
        assert r1_K < np.sqrt(tk_K[1] * tk_K[2])
        P1_K, P2_K = float(np.sum(tk_K)), float(np.sum(tk_K ** 2))
        D1_K = float(np.sum(tk_K / (tk_K - r1_K)))
        rhs_K = 4.0 * (P2_K + r1_K * P1_K) / (P1_K ** 2 - 4.0 * (r1_K ** 2))
        assert D1_K < rhs_K
        max_crit_ratio_K = max(max_crit_ratio_K, D1_K / rhs_K)

    print(
        f"  Check 9 PASSED. max_ode_rel={max_ode_rel_err:.2e}, max_crit_ratio=(S:{max_crit_ratio_S:.4f}, K:{max_crit_ratio_K:.4f})"
    )
    return {
        "N_checked": [4, 5, 6, 8, 12],
        "max_ode_rel_err": max_ode_rel_err,
        "max_dS_rel_err": max_dS_rel_err,
        "max_dK_rel_err": max_dK_rel_err,
        "max_smallA_excess_S": max_smallA_excess_S,
        "max_smallA_excess_K": max_smallA_excess_K,
        "max_crit_ratio_S": max_crit_ratio_S,
        "max_crit_ratio_K": max_crit_ratio_K,
        "passed": True,
    }


def main() -> None:
    t0 = time.time()
    report = {
        "check_1": check_1_hermitian_tilt(),
        "check_2": check_2_cumulant_formulas(),
        "check_3": check_3_vandermonde_kkt(),
        "check_4": check_4_variational_and_concavity(),
        "check_5": check_5_monte_carlo_10000(),
        "check_6": check_6_N2_exact_upper_bounds(),
        "check_7": check_7_N3_exact_upper_bounds(),
        "check_8": check_8_general_N_upper_and_realizability(),
        "check_9": check_9_general_N_upper_quasiconcavity(),
    }
    elapsed = time.time() - t0
    report["elapsed_seconds"] = elapsed
    out_path = os.path.join(_TESTS_DIR, "verification_report.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nALL 9 VERIFICATION CHECKS PASSED in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
