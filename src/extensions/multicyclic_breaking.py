"""Part II: Spectral Theory of Multicyclic Breaking Mechanisms for FPT Skewness and Kurtosis.

Analyzes the three canonical mechanisms by which multicyclic or branched Markov networks
leave the unicyclic Chebyshev band-polynomial class P_N(A) and violate the sharp unicyclic
Wampler-Barato bounds:
  II-A. Off-cycle reversible kinetic trap (localized pole in R(t)) -> unbounded upper blowup.
  II-B. Equal-affinity parallel pathways (rational R(t), Hermitian H_theta) -> lower violation
        with zero cycle-affinity dispersion.
  II-C. Multi-affinity cycle mixing (non-Hermitian harmonics) -> sign reversal to K < 0, S < 0
        and linear divergence to -infinity with A_max.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
import sympy as sp

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import wb_zolotarev as wz


def general_network_FPT_SK(W: np.ndarray) -> Dict[str, float]:
    """Exact large-threshold entropy-FPT cumulants (S_FPT, K_FPT) for an ergodic CTMC.

    Convention: W[j, i] = transition rate i -> j for i != j, and W[i, i] = -sum_{j!=i} W[j, i].
    Uses exact 4th-order Drazin / group-inverse perturbation of the entropy-tilted generator
    L(z)[j, i] = W[j, i] * (W[j, i] / W[i, j])^z.
    """
    N = W.shape[0]
    A_edge = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j and W[j, i] > 0.0 and W[i, j] > 0.0:
                A_edge[j, i] = np.log(W[j, i] / W[i, j])

    L = [W.copy()]
    for m in range(1, 5):
        Lm = W * (A_edge ** m)
        np.fill_diagonal(Lm, 0.0)
        L.append(Lm)

    M = L[0].copy()
    M[-1, :] = 1.0
    rhs = np.zeros(N, dtype=np.float64)
    rhs[-1] = 1.0
    pi = np.linalg.solve(M, rhs)
    ones = np.ones(N, dtype=np.float64)
    A_inv = np.linalg.inv(L[0] - np.outer(pi, ones))

    v = [pi]
    lam = [0.0]
    fact = [1.0, 1.0, 2.0, 6.0, 24.0]
    for n in range(1, 5):
        rhs_sum = np.zeros(N, dtype=np.float64)
        for m in range(1, n + 1):
            rhs_sum += (L[m] / fact[m]) @ v[n - m]
        lam_n = float(ones @ rhs_sum)
        lam.append(lam_n)
        b_n = np.zeros(N, dtype=np.float64)
        for k in range(1, n + 1):
            b_n += lam[k] * v[n - k]
        b_n -= rhs_sum
        v.append(A_inv @ b_n)

    c1 = lam[1]
    c2 = 2.0 * lam[2]
    c3 = 6.0 * lam[3]
    c4 = 24.0 * lam[4]

    g2 = c2 / c1
    g3 = (3.0 * c2 * c2 - c1 * c3) / (c1 * c1)
    g4 = (15.0 * c2 ** 3 - 10.0 * c1 * c2 * c3 + (c1 ** 2) * c4) / (c1 ** 3)
    return {
        "c1": float(c1),
        "c2": float(c2),
        "c3": float(c3),
        "c4": float(c4),
        "g2": float(g2),
        "g3": float(g3),
        "g4": float(g4),
        "S_FPT": float(g3 / (g2 ** 1.5)),
        "K_FPT": float(g4 / (g2 ** 2)),
    }


def general_network_FPT_SK_mp(W: np.ndarray, dps: int = 80) -> Dict[str, object]:
    """Arbitrary-precision (mpmath) 4th-order Drazin/group-inverse perturbation for (S_FPT, K_FPT).

    Accepts either float64 or mpmath matrices and avoids catastrophic float64 cancellation on
    ill-conditioned generators.
    """
    import mpmath as mp

    mp.mp.dps = dps
    N = len(W) if not isinstance(W, np.ndarray) else W.shape[0]
    W_mp = mp.matrix(N, N)
    for i in range(N):
        for j in range(N):
            W_mp[j, i] = mp.mpf(W[j, i]) if isinstance(W, np.ndarray) else mp.mpf(W[j][i])
    for i in range(N):
        W_mp[i, i] = -sum(W_mp[j, i] for j in range(N) if j != i)

    A_edge = mp.matrix(N, N)
    for i in range(N):
        for j in range(N):
            if i != j and W_mp[j, i] > 0 and W_mp[i, j] > 0:
                A_edge[j, i] = mp.log(W_mp[j, i] / W_mp[i, j])

    L = [W_mp.copy()]
    for m in range(1, 5):
        Lm = mp.matrix(N, N)
        for i in range(N):
            for j in range(N):
                if i != j and W_mp[j, i] > 0:
                    Lm[j, i] = W_mp[j, i] * (A_edge[j, i] ** m)
        L.append(Lm)

    M = L[0].copy()
    for i in range(N):
        M[N - 1, i] = mp.mpf(1)
    rhs_pi = mp.zeros(N, 1)
    rhs_pi[N - 1] = mp.mpf(1)
    pi = mp.lu_solve(M, rhs_pi)

    G = L[0].copy()
    for j in range(N):
        for i in range(N):
            G[j, i] -= pi[j]

    v = [pi]
    lam = [mp.mpf(0)]
    fact = [mp.mpf(1), mp.mpf(1), mp.mpf(2), mp.mpf(6), mp.mpf(24)]
    for n in range(1, 5):
        rhs_sum = mp.zeros(N, 1)
        for m in range(1, n + 1):
            rhs_sum += (L[m] / fact[m]) * v[n - m]
        lam_n = sum(rhs_sum)
        lam.append(lam_n)
        b_n = mp.zeros(N, 1)
        for k in range(1, n + 1):
            b_n += lam[k] * v[n - k]
        b_n -= rhs_sum
        v.append(mp.lu_solve(G, b_n))

    c1, c2, c3, c4 = lam[1], 2 * lam[2], 6 * lam[3], 24 * lam[4]
    g2 = c2 / c1
    g3 = (3 * c2 * c2 - c1 * c3) / (c1 * c1)
    g4 = (15 * c2 ** 3 - 10 * c1 * c2 * c3 + (c1 ** 2) * c4) / (c1 ** 3)
    return {
        "c1": float(c1),
        "c2": float(c2),
        "c3": float(c3),
        "c4": float(c4),
        "g2": float(g2),
        "g3": float(g3),
        "g4": float(g4),
        "S_FPT": float(g3 / (g2 ** mp.mpf("1.5"))),
        "K_FPT": float(g4 / (g2 ** 2)),
        "S_mp_str": mp.nstr(g3 / (g2 ** mp.mpf("1.5")), 25),
        "K_mp_str": mp.nstr(g4 / (g2 ** 2), 25),
    }


def general_network_FPT_SK_fd(W: np.ndarray, h: float = 0.01) -> Dict[str, float]:
    """Independent 50-digit mpmath Vandermonde differentiation check of lambda(z) at z = 0."""
    import mpmath as mp

    mp.mp.dps = 50
    N = W.shape[0]
    A_edge = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j and W[j, i] > 0.0 and W[i, j] > 0.0:
                A_edge[j, i] = np.log(W[j, i] / W[i, j])

    def pf_eig(z_val):
        Lz = mp.matrix(N, N)
        for i in range(N):
            for j in range(N):
                if i == j:
                    Lz[i, i] = mp.mpf(float(W[i, i]))
                elif W[j, i] > 0.0:
                    Lz[j, i] = mp.mpf(float(W[j, i])) * mp.exp(z_val * mp.mpf(float(A_edge[j, i])))
        eigs = mp.eig(Lz)[0]
        return max(mp.re(e) for e in eigs)

    # Exact 7-point Vandermonde weights for derivatives 1..4
    pts = [mp.mpf(k) * mp.mpf(h) for k in range(-3, 4)]
    vals = [pf_eig(z) for z in pts]
    V = mp.matrix([[pts[i] ** j / mp.factorial(j) for j in range(7)] for i in range(7)])
    coeffs = mp.lu_solve(V, mp.matrix(vals))
    c1, c2, c3, c4 = [float(coeffs[k]) for k in range(1, 5)]

    g2 = c2 / c1
    g3 = (3.0 * c2 * c2 - c1 * c3) / (c1 * c1)
    g4 = (15.0 * c2 ** 3 - 10.0 * c1 * c2 * c3 + (c1 ** 2) * c4) / (c1 ** 3)
    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "S_FPT": float(g3 / (g2 ** 1.5)),
        "K_FPT": float(g4 / (g2 ** 2)),
    }


def universal_unicyclic_floors() -> Dict[str, float]:
    """Exact universal lower floors over all unicyclic networks (all N >= 1, A > 0)."""
    res_s = minimize_scalar(wz.s_1stage, bounds=(0.5, 8.0), method="bounded", options={"xatol": 1e-13})
    res_k = minimize_scalar(wz.k_1stage, bounds=(0.5, 8.0), method="bounded", options={"xatol": 1e-13})
    return {
        "S_uni_min": float(res_s.fun),
        "a_S_min": float(res_s.x),
        "K_uni_min": float(res_k.fun),
        "a_K_min": float(res_k.x),
    }


# =============================================================================
# Mechanism II-A: Off-cycle reversible kinetic trap
# =============================================================================

def verify_trap_symbolic() -> Dict[str, object]:
    """Symbolically prove the exact ring+trap cumulant blowup and localized pole."""
    f1, f2, f3, f4, gam, rho = sp.symbols("f1 f2 f3 f4 gam rho", positive=True)
    c1, c2, c3, c4, z = sp.symbols("c1 c2 c3 c4 z")
    fz = f1 * z + f2 * z ** 2 / 2 + f3 * z ** 3 / 6 + f4 * z ** 4 / 24
    lz = c1 * z + c2 * z ** 2 / 2 + c3 * z ** 3 / 6 + c4 * z ** 4 / 24
    eq = sp.Poly(sp.expand(lz ** 2 + (gam * (1 + rho) - fz) * lz - gam * fz), z)
    sol1 = sp.solve(eq.nth(1), c1)[0]
    sol2 = sp.solve(eq.nth(2).subs(c1, sol1), c2)[0]
    sol3 = sp.solve(eq.nth(3).subs({c1: sol1, c2: sol2}), c3)[0]
    sol4 = sp.solve(eq.nth(4).subs({c1: sol1, c2: sol2, c3: sol3}), c4)[0]

    g2_t = sp.together(sol2 / sol1)
    g3_t = sp.together((3 * sol2 ** 2 - sol1 * sol3) / sol1 ** 2)
    g4_t = sp.together((15 * sol2 ** 3 - 10 * sol1 * sol2 * sol3 + sol1 ** 2 * sol4) / sol1 ** 3)

    eps = sp.Symbol("eps", positive=True)
    g2_0 = sp.simplify(sp.limit(eps * g2_t.subs(gam, eps), eps, 0))
    g3_0 = sp.simplify(sp.limit(eps ** 2 * g3_t.subs(gam, eps), eps, 0))
    g4_0 = sp.simplify(sp.limit(eps ** 3 * g4_t.subs(gam, eps), eps, 0))
    S_lead = sp.simplify(g3_0 / g2_0 ** sp.Rational(3, 2))
    K_lead = sp.simplify(g4_0 / g2_0 ** 2)

    S_expected = 3 * sp.sqrt(2) * sp.sqrt(f1) / (2 * sp.sqrt(rho))
    K_expected = 6 * f1 / rho
    assert sp.simplify(S_lead - S_expected) == 0, f"S_lead={S_lead}"
    assert sp.simplify(K_lead - K_expected) == 0, f"K_lead={K_lead}"

    # Also verify exact intermediate singular limits of the rescaled quadratic (lam+1)*(lam - f1*z) + r*lam = 0
    r_eff = sp.Symbol("r_eff", positive=True)
    eq_lim = sp.Poly(sp.expand((lz + 1) * (lz - f1 * z) + r_eff * lz), z)
    l1 = sp.solve(eq_lim.nth(1), c1)[0]
    l2 = sp.solve(eq_lim.nth(2).subs(c1, l1), c2)[0]
    l3 = sp.solve(eq_lim.nth(3).subs({c1: l1, c2: l2}), c3)[0]
    l4 = sp.solve(eq_lim.nth(4).subs({c1: l1, c2: l2, c3: l3}), c4)[0]
    g2_lim = sp.factor(l2 / l1)
    g3_lim = sp.factor((3 * l2 ** 2 - l1 * l3) / l1 ** 2)
    g4_lim = sp.factor((15 * l2 ** 3 - 10 * l1 * l2 * l3 + l1 ** 2 * l4) / l1 ** 3)
    assert sp.simplify(g2_lim - 2 * r_eff * f1 / (1 + r_eff) ** 2) == 0, f"g2_lim={g2_lim}"
    assert sp.simplify(g3_lim - 6 * r_eff * f1 ** 2 / (1 + r_eff) ** 3) == 0, f"g3_lim={g3_lim}"
    assert sp.simplify(g4_lim - 24 * r_eff * f1 ** 3 / (1 + r_eff) ** 4) == 0, f"g4_lim={g4_lim}"
    assert sp.simplify(g3_lim / g2_lim ** sp.Rational(3, 2) - 3 * sp.sqrt(2) * sp.sqrt(f1) / (2 * sp.sqrt(r_eff))) == 0
    assert sp.simplify(g4_lim / g2_lim ** 2 - 6 * f1 / r_eff) == 0

    # Verify rational Floquet discriminant pole for 3-ring + 1 dangling trap
    t_s, kin, Gp, Gm = sp.symbols("t kin Gp Gm", positive=True)
    k0p, k1p, k2p, k0m, k1m, k2m = sp.symbols("k0p k1p k2p k0m k1m k2m", positive=True)
    L_t = sp.Matrix([
        [-(k0p + k2m + kin), k0m, k2p * sp.exp(z), gam],
        [k0p, -(k1p + k0m), k1m, 0],
        [k2m * sp.exp(-z), k1p, -(k2p + k1m), 0],
        [kin, 0, 0, -gam],
    ])
    det_diff = sp.simplify((t_s * sp.eye(4) - L_t).det() - (t_s * sp.eye(4) - L_t.subs(z, 0)).det())
    expected_diff = -(t_s + gam) * (k0p * k1p * k2p * (sp.exp(z) - 1) + k0m * k1m * k2m * (sp.exp(-z) - 1))
    assert sp.simplify(sp.expand(det_diff - expected_diff)) == 0, "Trap Floquet factorization failed"

    return {
        "g2_lead_formula": "2 * r * f1 / (1 + r)^2",
        "g3_lead_formula": "6 * r * f1^2 / (1 + r)^3",
        "g4_lead_formula": "24 * r * f1^3 / (1 + r)^4",
        "S_lead_formula": "3/sqrt(2) * sqrt(f1 / r)",
        "K_lead_formula": "6 * f1 / r",
        "floquet_pole": "t = -gamma",
        "passed": True,
    }


def build_trap_ring(N_ring: int, A: float, k_in: float, k_out: float) -> np.ndarray:
    """Uniform N_ring-state cycle (N_ring >= 3) with affinity A plus one reversible trap attached to state 0.

    Note: a 2-state cycle has two parallel edges between the same state pair (0, 1), whose
    channel-resolved entropy rewards cannot be encoded in a single transition-rate matrix W.
    """
    if N_ring < 3:
        raise ValueError(
            "build_trap_ring requires N_ring >= 3; a 2-state cycle has parallel edges between "
            "states (0, 1) whose per-channel entropy rewards cannot be represented in a single "
            "transition-rate matrix W."
        )
    N = N_ring + 1
    kp = float(np.exp(A / (2.0 * N_ring)))
    km = float(np.exp(-A / (2.0 * N_ring)))
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N_ring):
        j = (i + 1) % N_ring
        W[j, i] = kp
        W[i, j] = km
    W[N_ring, 0] = k_in
    W[0, N_ring] = k_out
    for i in range(N):
        W[i, i] = -float(np.sum(W[:, i]) - W[i, i])
    return W


def sweep_trap_blowup(
    N_ring: int = 3,
    A: float = 2.0,
    rho: float = 0.5,
    gammas: Sequence[float] = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001),
) -> Dict[str, object]:
    """Sweep escape rate gamma -> 0+ at fixed trap occupancy ratio rho = k_in / gamma."""
    # For a uniform N_ring cycle with rates exp(±A/(2N_ring)), f1 = 2*A*sinh(A/(2N_ring))/N_ring.
    # Attaching the trap to a single state (ring occupancy pi_0 = 1/N_ring) gives effective
    # trap ratio rho_eff = pi_trap / pi_ring = rho / N_ring.
    f1 = 2.0 * A * float(np.sinh(A / (2.0 * N_ring))) / N_ring
    rho_eff = rho / float(N_ring)
    S_asy_coeff = 3.0 * np.sqrt(f1 / (2.0 * rho_eff))
    K_asy_coeff = 6.0 * f1 / rho_eff

    rows = []
    for g in gammas:
        W = build_trap_ring(N_ring, A, rho * g, g)
        res = general_network_FPT_SK(W)
        rows.append({
            "gamma": float(g),
            "k_in": float(rho * g),
            "S_FPT": res["S_FPT"],
            "K_FPT": res["K_FPT"],
            "g2": res["g2"],
            "S_sqrt_gamma": res["S_FPT"] * float(np.sqrt(g)),
            "K_gamma": res["K_FPT"] * float(g),
            "dS_burst": float(f1 / (rho_eff * g)),
        })
    return {
        "N_ring": N_ring,
        "A": A,
        "rho": rho,
        "f1": float(f1),
        "S_asy_coeff": float(S_asy_coeff),
        "K_asy_coeff": float(K_asy_coeff),
        "rows": rows,
    }


# =============================================================================
# Mechanism II-B: Equal-affinity parallel pathways (Theta graph)
# =============================================================================

def verify_equal_affinity_theta_symbolic() -> Dict[str, object]:
    """Symbolically prove that the 4-state equal-affinity Theta graph has a rational
    Floquet discriminant with a degree-1 denominator Q(t) = (t + k_1) + (t + k_3) while
    remaining Hermitian under the similarity tilt H_theta = D^{-1} L(-A/2 + i*theta) D.
    """
    t_s, z = sp.symbols("t z", real=True)
    # 4 states: 0, 1, 2, 3. Edges: (0,1), (1,2), (0,3), (3,2), return (2,0) tilted by e^{\pm z}
    u01, w01, u12, w12 = sp.symbols("u01 w01 u12 w12", positive=True)
    u03, w03, u32, w32 = sp.symbols("u03 w03 u32 w32", positive=True)
    ur, wr = sp.symbols("ur wr", positive=True)

    L = sp.zeros(4, 4)
    def add(src, dst, fwd, bwd, ep=1, em=1):
        L[dst, src] += fwd * ep
        L[src, src] -= fwd
        L[src, dst] += bwd * em
        L[dst, dst] -= bwd

    add(0, 1, u01, w01)
    add(1, 2, u12, w12)
    add(0, 3, u03, w03)
    add(3, 2, u32, w32)
    add(2, 0, ur, wr, sp.exp(z), sp.exp(-z))

    det_diff = sp.expand((t_s * sp.eye(4) - L).det() - (t_s * sp.eye(4) - L.subs(z, 0)).det())
    Gp1, Gm1 = u01 * u12 * ur, w01 * w12 * wr
    Gp2, Gm2 = u03 * u32 * ur, w03 * w32 * wr
    Q1 = t_s + w03 + u32
    Q2 = t_s + w01 + u12
    expected = -(Gp1 * Q1 + Gp2 * Q2) * (sp.exp(z) - 1) - (Gm1 * Q1 + Gm2 * Q2) * (sp.exp(-z) - 1)
    assert sp.simplify(det_diff - sp.expand(expected)) == 0, "Theta Floquet identity failed"

    # Check exact equal-affinity condition: Gp1/Gm1 == Gp2/Gm2 == exp(A)
    theta = sp.Symbol("theta", real=True)
    w32_eq = u03 * u32 * w01 * w12 / (u01 * u12 * w03)
    eA_sym = (u01 * u12 * ur) / (w01 * w12 * wr)
    L_eq = L.subs(w32, w32_eq).subs(z, -sp.log(eA_sym) / 2 + sp.I * theta)
    d1 = sp.sqrt(u01 / w01)
    d2 = sp.sqrt(u01 * u12 / (w01 * w12))
    d3 = sp.sqrt(u03 / w03)
    D = sp.diag(1, d1, d2, d3)
    H_theta = D.inv() * L_eq * D
    herm_diff = H_theta - H_theta.conjugate().T
    for i in range(4):
        for j in range(4):
            assert sp.simplify(sp.expand(sp.powsimp(herm_diff[i, j], force=True))) == 0, f"H_theta not Hermitian at ({i},{j})"

    # Verify non-degenerate rational Floquet discriminant has degree-1 factor Q_tot(t) = Gp1*Q1 + Gp2*Q2
    Q_tot = sp.expand(Gp1 * Q1 + Gp2 * Q2)
    assert sp.Poly(Q_tot, t_s).degree() == 1
    return {
        "Q_degree": 1,
        "hermitian_verified": True,
        "non_degeneracy": "w03 + u32 != w01 + u12 (prevents pole-zero cancellation)",
        "D_diag": "[1, sqrt(u01/w01), sqrt(u01*u12/(w01*w12)), sqrt(u03/w03)]",
        "pole_formula": "t_pole = -(Gp1*(w03+u32) + Gp2*(w01+u12)) / (Gp1 + Gp2)",
        "passed": True,
    }


def exact_integer_equal_affinity_theta() -> Dict[str, object]:
    """Exact small-integer equal-affinity 4-state Theta witness (e^A = 7, A = ln 7).

    Edge rates (fwd, bwd):
      0 <-> 1: (64, 1),   1 <-> 2: (1, 32),
      0 <-> 3: (128, 128), 3 <-> 2: (128, 64),
      2 <-> 0: (56, 16).
    Both cycles satisfy Gp/Gm = 7 exactly; max/min rate ratio is 128 (well-conditioned).
    """
    import mpmath as mp

    edges = [(0, 1, 64, 1), (1, 2, 1, 32), (0, 3, 128, 128), (3, 2, 128, 64), (2, 0, 56, 16)]
    u01, w01, u12, w12, u03, w03, u32, w32, ur, wr = [sp.Integer(x) for x in (64, 1, 1, 32, 128, 128, 128, 64, 56, 16)]
    Gp1, Gm1 = u01 * u12 * ur, w01 * w12 * wr
    Gp2, Gm2 = u03 * u32 * ur, w03 * w32 * wr
    assert Gp1 == 7 * Gm1 and Gp2 == 7 * Gm2

    W_sp = sp.zeros(4, 4)
    W_np = np.zeros((4, 4), dtype=np.float64)
    for src, dst, f, b in edges:
        W_sp[dst, src] = f
        W_sp[src, dst] = b
        W_np[dst, src] = float(f)
        W_np[src, dst] = float(b)
    for i in range(4):
        W_sp[i, i] = -sum(W_sp[j, i] for j in range(4) if j != i)
        W_np[i, i] = -float(np.sum(W_np[:, i]) - W_np[i, i])

    t, q = sp.symbols("t q")
    P = sp.expand((t * sp.eye(4) - W_sp).det())
    U = sp.expand(Gp1 * (t + w03 + u32) + Gp2 * (t + w01 + u12))
    V = U / 7
    assert sp.gcd(P, U) == 1, "Unexpected pole-zero cancellation"

    k1, k2, k3, k4 = sp.symbols("k1 k2 k3 k4")
    lam_q = k1 * q + k2 * q ** 2 / 2 + k3 * q ** 3 / 6 + k4 * q ** 4 / 24
    eq_rat = sp.series(P.subs(t, -q) - U.subs(t, -q) * (sp.exp(-lam_q) - 1) - V.subs(t, -q) * (sp.exp(lam_q) - 1), q, 0, 5).removeO()
    pq = sp.Poly(sp.expand(eq_rat), q)
    s1 = sp.solve(pq.nth(1), k1)[0]
    s2 = sp.solve(pq.nth(2).subs(k1, s1), k2)[0]
    s3 = sp.solve(pq.nth(3).subs({k1: s1, k2: s2}), k3)[0]
    s4 = sp.solve(pq.nth(4).subs({k1: s1, k2: s2, k3: s3}), k4)[0]

    mp.mp.dps = 80
    A_mp = mp.log(7)
    f_r = lambda r: mp.mpf(int(r.p)) / mp.mpf(int(r.q))
    S_ex = mp.sqrt(A_mp) * f_r(s3) / (f_r(s2) ** mp.mpf("1.5"))
    K_ex = A_mp * f_r(s4) / (f_r(s2) ** 2)
    mp_chk = general_network_FPT_SK_mp(W_np, dps=80)
    assert abs(float(S_ex) - mp_chk["S_FPT"]) < 1e-13
    assert abs(float(K_ex) - mp_chk["K_FPT"]) < 1e-12

    return {
        "eA": 7,
        "A": float(A_mp),
        "edges": {"0<->1": [64, 1], "1<->2": [1, 32], "0<->3": [128, 128], "3<->2": [128, 64], "2<->0": [56, 16]},
        "Q_tot": str(sp.factor(U)),
        "t_pole": "-768/257",
        "gcd_P_Q": 1,
        "cycle_time_cumulants": {"k1": str(s1), "k2": str(s2), "k3": str(s3), "k4": str(s4)},
        "S_FPT": float(S_ex),
        "K_FPT": float(K_ex),
        "S_mp_str": mp.nstr(S_ex, 25),
        "K_mp_str": mp.nstr(K_ex, 25),
        "W": W_np.tolist(),
    }


def build_theta_rates(
    s_vec: Sequence[float],
    a_ret: float,
    a01: float,
    a12: float,
    a03: float,
    a32: float,
) -> np.ndarray:
    """Build 4-state Theta-graph generator W from edge conductance scales s and edge affinities."""
    s_ret, s01, s12, s03, s32 = [float(x) for x in s_vec]
    W = np.zeros((4, 4), dtype=np.float64)

    def add_edge(u: int, v: int, s: float, aff: float) -> None:
        W[v, u] = s * float(np.exp(0.5 * aff))
        W[u, v] = s * float(np.exp(-0.5 * aff))

    add_edge(2, 0, s_ret, a_ret)
    add_edge(0, 1, s01, a01)
    add_edge(1, 2, s12, a12)
    add_edge(0, 3, s03, a03)
    add_edge(3, 2, s32, a32)
    for i in range(4):
        W[i, i] = -float(np.sum(W[:, i]) - W[i, i])
    return W


def optimize_equal_affinity_theta(
    A: float,
    target: str = "S",
    n_starts: int = 16,
    seed: int = 2026,
) -> Dict[str, object]:
    """Minimize S_FPT or K_FPT over equal-affinity 4-state Theta graphs (both cycles affinity A)."""
    rng = np.random.default_rng(seed + int(round(100 * A)) + (0 if target == "S" else 1000))

    def unpack(x: np.ndarray) -> np.ndarray:
        log_s = np.clip(x[:5], -4.5, 4.5)
        a_ret = float(np.clip(x[5], -5.0, 5.0))
        a01 = float(np.clip(x[6], -5.0, 5.0))
        a03 = float(np.clip(x[7], -5.0, 5.0))
        a_path = A - a_ret
        a12 = a_path - a01
        a32 = a_path - a03
        return build_theta_rates(np.exp(log_s), a_ret, a01, a12, a03, a32)

    def _cond_G(W: np.ndarray) -> float:
        M = W.copy()
        M[-1, :] = 1.0
        rhs = np.zeros(4, dtype=np.float64)
        rhs[-1] = 1.0
        pi = np.linalg.solve(M, rhs)
        return float(np.linalg.cond(W - np.outer(pi, np.ones(4, dtype=np.float64))))

    def obj(x: np.ndarray) -> float:
        try:
            W = unpack(x)
            cond_g = _cond_G(W)
            if not np.isfinite(cond_g) or cond_g > 5e6:
                return 1e6
            res = general_network_FPT_SK(W)
            val = res["S_FPT"] if target == "S" else res["K_FPT"]
            if not np.isfinite(val) or res["c1"] <= 1e-10 or res["g2"] <= 1e-10:
                return 1e6
            pen = 0.0 if cond_g <= 5e5 else 1e-5 * (cond_g - 5e5)
            return float(val) + pen
        except Exception:
            return 1e6

    best_val = 1e9
    best_x = None
    for _ in range(n_starts):
        x0 = np.concatenate([rng.normal(0.0, 1.5, 5), rng.normal(0.0, 1.2, 3)])
        sol = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-5, "fatol": 1e-7})
        if sol.fun < best_val:
            best_val = float(sol.fun)
            best_x = sol.x.copy()
    # Polish best solution with Powell
    sol2 = minimize(obj, best_x, method="Powell", options={"maxiter": 400, "ftol": 1e-9})
    if sol2.fun < best_val:
        best_val = float(sol2.fun)
        best_x = sol2.x.copy()

    W_best = unpack(best_x)
    cond_g = _cond_G(W_best)
    res_fp64 = general_network_FPT_SK(W_best)
    res_mp = general_network_FPT_SK_mp(W_best, dps=80)
    uni_min_S = min(wz.s_1stage(A / n) for n in range(1, 5))
    uni_min_K = min(wz.k_1stage(A / n) for n in range(1, 5))
    return {
        "A": float(A),
        "target": target,
        "S_FPT": res_mp["S_FPT"],
        "K_FPT": res_mp["K_FPT"],
        "S_FPT_fp64": res_fp64["S_FPT"],
        "K_FPT_fp64": res_fp64["K_FPT"],
        "mp_diff_S": abs(res_fp64["S_FPT"] - res_mp["S_FPT"]),
        "mp_diff_K": abs(res_fp64["K_FPT"] - res_mp["K_FPT"]),
        "cond_G": cond_g,
        "uni_min_S": float(uni_min_S),
        "uni_min_K": float(uni_min_K),
        "uni_min_N_range": "1..4",
        "violation": float((res_mp["S_FPT"] - uni_min_S) if target == "S" else (res_mp["K_FPT"] - uni_min_K)),
        "W": W_best.tolist(),
    }


# =============================================================================
# Mechanism II-C: Multi-affinity cycle mixing (2-channel exact theory & Theta)
# =============================================================================

def exact_2channel_min(a: float) -> Dict[str, float]:
    """Exact minimum of S_FPT and K_FPT over y > 0 in the 2-channel mixing model:
      c1 = 1 + (t/a)*y,  c2 = 2 + y,  c3 = a*t*y,  c4 = a^2*y,   t = tanh(a/2).
    Uses a wide log-grid search followed by bounded local refinement to prevent bracket misses.
    """
    t = float(np.tanh(a / 2.0))

    def eval_S(ly: float) -> float:
        y = float(np.exp(ly))
        c1 = 1.0 + (t / a) * y
        c2 = 2.0 + y
        c3 = a * t * y
        return float((3.0 * c2 * c2 - c1 * c3) / (np.sqrt(c1) * (c2 ** 1.5)))

    def eval_K(ly: float) -> float:
        y = float(np.exp(ly))
        c1 = 1.0 + (t / a) * y
        c2 = 2.0 + y
        c3 = a * t * y
        c4 = a * a * y
        return float((15.0 * c2 ** 3 - 10.0 * c1 * c2 * c3 + (c1 ** 2) * c4) / (c1 * c2 * c2))

    grid = np.linspace(np.log(1e-6), np.log(1e8), 4000)
    vals_S = np.array([eval_S(ly) for ly in grid])
    vals_K = np.array([eval_K(ly) for ly in grid])

    iS = int(np.argmin(vals_S))
    loS = grid[max(0, iS - 2)]
    hiS = grid[min(len(grid) - 1, iS + 2)]
    rS = minimize_scalar(eval_S, bounds=(loS, hiS), method="bounded", options={"xatol": 1e-12})

    iK = int(np.argmin(vals_K))
    loK = grid[max(0, iK - 2)]
    hiK = grid[min(len(grid) - 1, iK + 2)]
    rK = minimize_scalar(eval_K, bounds=(loK, hiK), method="bounded", options={"xatol": 1e-12})

    # Include pure channel-2 endpoints y -> inf (unicyclic s(a), k(a))
    s_end = wz.s_1stage(a)
    k_end = wz.k_1stage(a)
    S_min, y_S = (float(rS.fun), float(np.exp(rS.x))) if rS.fun < s_end else (s_end, float("inf"))
    K_min, y_K = (float(rK.fun), float(np.exp(rK.x))) if rK.fun < k_end else (k_end, float("inf"))
    return {"a": float(a), "S_min": S_min, "y_S": y_S, "K_min": K_min, "y_K": y_K, "s_1stage": s_end, "k_1stage": k_end}


def verify_2channel_thresholds_symbolic() -> Dict[str, object]:
    """Compute exact onset thresholds, sign-reversal thresholds, and asymptotic linear slopes."""
    a_sym, x_sym, al = sp.symbols("a x al", positive=True)
    t_sym = sp.tanh(a_sym / 2)
    c1_x = x_sym + t_sym / a_sym
    c2_x = 2 * x_sym + 1
    c3_x = a_sym * t_sym
    c4_x = a_sym ** 2
    S_x = (3 * c2_x ** 2 - c1_x * c3_x) / (sp.sqrt(c1_x) * c2_x ** sp.Rational(3, 2))
    K_x = (15 * c2_x ** 3 - 10 * c1_x * c2_x * c3_x + c1_x ** 2 * c4_x) / (c1_x * c2_x ** 2)
    dS0 = sp.simplify(sp.diff(S_x, x_sym).subs(x_sym, 0))
    dK0 = sp.simplify(sp.diff(K_x, x_sym).subs(x_sym, 0))

    a_S_break = float(brentq(lambda av: float(dS0.subs(a_sym, av).evalf()), 0.5, 5.0, xtol=1e-13))
    a_K_break = float(brentq(lambda av: float(dK0.subs(a_sym, av).evalf()), 0.5, 5.0, xtol=1e-13))

    A_K0 = float(brentq(lambda av: exact_2channel_min(av)["K_min"], 12.0, 20.0, xtol=1e-12))
    A_S0 = float(brentq(lambda av: exact_2channel_min(av)["S_min"], 18.0, 26.0, xtol=1e-12))

    # Exact asymptotic linear slopes as a -> inf:
    # S: y = O(1), c1 -> 1, c2 = 2+y, c3 = a*y => S/a -> -y / (2+y)^{3/2}, min at y=4 -> -2/(3*sqrt(6))
    y_s = sp.Symbol("y_s", positive=True)
    slope_S_expr = -y_s / (2 + y_s) ** sp.Rational(3, 2)
    y_S_opt = sp.solve(sp.diff(slope_S_expr, y_s), y_s)[0]
    slope_S = float(slope_S_expr.subs(y_s, y_S_opt).evalf())
    assert sp.simplify(slope_S_expr.subs(y_s, y_S_opt) + 2 / (3 * sp.sqrt(6))) == 0

    # K: y = al*a, c1 = 1+al, c2 = al*a, c3 = al*a^2, c4 = al*a^3
    slope_K_expr = sp.simplify((15 * al ** 3 - 10 * (1 + al) * al ** 2 + (1 + al) ** 2 * al) / ((1 + al) * al ** 2))
    rts = [rt for rt in sp.solve(sp.numer(sp.diff(slope_K_expr, al)), al) if float(rt.evalf()) > 0]
    alpha_K_opt = rts[0]
    slope_K_sym = sp.simplify(slope_K_expr.subs(al, alpha_K_opt))
    assert sp.simplify(slope_K_sym - (-10 + 2 * sp.sqrt(15))) == 0
    slope_K = float(slope_K_sym.evalf())

    return {
        "a_S_break": a_S_break,
        "a_K_break": a_K_break,
        "A_K0": A_K0,
        "A_S0": A_S0,
        "slope_S": slope_S,
        "slope_S_exact": "-2 / (3 * sqrt(6))",
        "y_S_opt_inf": int(y_S_opt),
        "slope_K": slope_K,
        "slope_K_exact": "-10 + 2 * sqrt(15)",
        "alpha_K_opt_inf": float(alpha_K_opt.evalf()),
        "alpha_K_opt_exact": "(1 + sqrt(15)) / 14",
    }


def make_multi_affinity_theta(A1: float, A2: float, eps: float, M: float = 1e5) -> np.ndarray:
    """Explicit positive-rate 4-state Theta graph realizing 2-channel mixing (A1 << A2)."""
    W = np.zeros((4, 4), dtype=np.float64)
    # Fast symmetric return 2 <-> 0
    W[0, 2] = M
    W[2, 0] = M
    # Fast-branch 1: 0 <-> 1 symmetric M; 1 <-> 2 affinity A1 with unit cycle EPR
    W[1, 0] = M
    W[0, 1] = M
    r1 = 1.0 / (A1 * float(np.sinh(0.5 * A1)))
    W[2, 1] = r1 * float(np.exp(0.5 * A1))
    W[1, 2] = r1 * float(np.exp(-0.5 * A1))
    # Rare high-affinity branch 2: 0 <-> 3 symmetric M; 3 <-> 2 affinity A2
    W[3, 0] = M
    W[0, 3] = M
    W[2, 3] = eps
    W[3, 2] = eps * float(np.exp(-A2))
    for i in range(4):
        W[i, i] = -float(np.sum(W[:, i]) - W[i, i])
    return W


def construct_multi_affinity_witnesses(
    A2_list: Sequence[float] = (5.0, 12.0, 20.0, 30.0, 40.0),
    A1: float = 0.05,
    M: float = 1e5,
) -> List[Dict[str, object]]:
    """Construct explicit positive-rate 4-state Theta-graph witnesses across A_max."""
    witnesses = []
    for A2 in A2_list:
        def fS(le: float) -> float:
            return general_network_FPT_SK(make_multi_affinity_theta(A1, A2, float(10.0 ** le), M=M))["S_FPT"]
        def fK(le: float) -> float:
            return general_network_FPT_SK(make_multi_affinity_theta(A1, A2, float(10.0 ** le), M=M))["K_FPT"]

        grid = np.linspace(-8.0, 1.0, 240)
        gS = [fS(le) for le in grid]
        gK = [fK(le) for le in grid]
        iS = int(np.argmin(gS))
        iK = int(np.argmin(gK))
        rS = minimize_scalar(fS, bounds=(grid[max(0, iS - 2)], grid[min(len(grid) - 1, iS + 2)]), method="bounded")
        rK = minimize_scalar(fK, bounds=(grid[max(0, iK - 2)], grid[min(len(grid) - 1, iK + 2)]), method="bounded")
        eps_S = float(10.0 ** rS.x)
        eps_K = float(10.0 ** rK.x)
        res_S = general_network_FPT_SK(make_multi_affinity_theta(A1, A2, eps_S, M=M))
        res_K = general_network_FPT_SK(make_multi_affinity_theta(A1, A2, eps_K, M=M))
        th = exact_2channel_min(A2)
        witnesses.append({
            "A1": A1,
            "A2": float(A2),
            "M": M,
            "eps_opt_S": eps_S,
            "S_min_theta": res_S["S_FPT"],
            "K_at_S_opt": res_S["K_FPT"],
            "S_min_2ch": th["S_min"],
            "eps_opt_K": eps_K,
            "K_min_theta": res_K["K_FPT"],
            "S_at_K_opt": res_K["S_FPT"],
            "K_min_2ch": th["K_min"],
        })
    return witnesses


if __name__ == "__main__":
    print("Universal floors:", universal_unicyclic_floors())
    print("Trap symbolic:", verify_trap_symbolic())
    print("Equal-affinity Theta symbolic:", verify_equal_affinity_theta_symbolic())
    print("2-channel thresholds:", verify_2channel_thresholds_symbolic())
    for A in [2.0, 4.0]:
        print(f"Equal-affinity Theta A={A} min S:", {k: v for k, v in optimize_equal_affinity_theta(A, "S", n_starts=12).items() if k != "W"})
