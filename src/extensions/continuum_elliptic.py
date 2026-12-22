"""Part I: Exact N -> infinity Continuum Elliptic Theory for Wampler-Barato Upper Bounds.

Derived from the universal 4-band-edge Pell-Zolotarev ODE:
    N^2 * (Z_tilde_{N,h}(t)^2 - 1) * (t - rho_1)^2 = Q_4(t) * Z_tilde'_{N,h}(t)^2
in the continuum limit x_4 = xi^2 / (N^2 * x_1 * x_2 * x_3) -> 0^+.

Yields exact root-free parametric curves in complete and incomplete elliptic integrals for:
  - S_max^(inf)(A)  for A > A_S^(inf)* = 2*pi / sqrt(3)
  - K_max^(inf)(A)  for A > A_K^(inf)* = 2*pi / 5^(1/4)
together with exact algebraic near-critical quadratic onset coefficients:
  - c_S^(inf) = 81*sqrt(2) / (32*pi^2)
  - c_K^(inf) = 30*(3*sqrt(5) - 5) / pi^2
and exact large-A exponential excesses over N = 2:
  - S_max^(inf)(A) - S_max^(2)(A) = 18*sqrt(A)*(A - 1)*exp(-2A) + O(A^(5/2)*exp(-3A))
  - K_max^(inf)(A) - K_max^(2)(A) = 96*A*(3A - 3 - 2*ln 2)*exp(-2A) + O(A^3*exp(-3A))
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ellipe, ellipeinc, ellipkinc, ellipkm1

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import wb_zolotarev as wz


A_S_INF_STAR = float(2.0 * np.pi / np.sqrt(3.0))
A_K_INF_STAR = float(2.0 * np.pi / (5.0 ** 0.25))
PHI_INV = float(0.5 * (np.sqrt(5.0) - 1.0))

C_S_ONSET_EXACT = float(81.0 * np.sqrt(2.0) / (32.0 * np.pi ** 2))
C_K_ONSET_EXACT = float(30.0 * (3.0 * np.sqrt(5.0) - 5.0) / (np.pi ** 2))
C_K1_LARGE_A_EXACT = float(-288.0 - 192.0 * np.log(2.0))


def _ellipk_safe(k2: float) -> float:
    """Cancellation-free K(k^2) using ellipkm1(1 - k2) when k2 is close to 1."""
    return float(ellipkm1(1.0 - k2))


def S_inf_param(r: float) -> Dict[str, float]:
    """Exact root-free parametric curve for S_max^(inf)(A), r in (0, 1).

    r -> 1^- approaches A_S^(inf)* = 2*pi/sqrt(3); r -> 0^+ approaches A -> infinity.
    """
    r = float(r)
    w1 = (r / (1.0 + r)) ** 2
    w2 = r * r
    w3 = 1.0
    k2 = (1.0 - r) * ((1.0 + r) ** 3) / (1.0 + 2.0 * r)
    K_k = _ellipk_safe(k2)
    E_k = float(ellipe(k2))
    rho = w1 + (w3 - w1) * E_k / K_k
    lam = rho * K_k / float(np.sqrt(w1 * w2 * w3 * (w3 - w1)))
    phi0 = float(np.arcsin(1.0 / (1.0 + r)))
    F0 = float(ellipkinc(phi0, k2))
    E0 = float(ellipeinc(phi0, k2))
    A = 4.0 * (E_k * F0 - K_k * E0 + K_k / float(np.sqrt(1.0 + 2.0 * r)))

    x1 = 1.0 / (lam * w1)
    x2 = 1.0 / (lam * w2)
    x3 = 1.0 / (lam * w3)
    xi = 1.0 / (lam * rho)
    P1 = x1 + x2 + x3
    P2 = x1 * x1 + x2 * x2 + x3 * x3
    v = 0.5 * (P1 - 2.0 * xi)
    S = float(np.sqrt(A) * P1 / np.sqrt(v))
    T4 = 0.125 * (P1 ** 3 + 6.0 * P1 * P2 + 8.0 * (x1 ** 3 + x2 ** 3 + x3 ** 3) - 6.0 * xi * (P1 ** 2 + 2.0 * P2))
    K_at_S = float(A * T4 / (v * v))
    return {"r": r, "A": A, "S": S, "K_at_S": K_at_S, "v": v, "k2": k2, "x1": x1, "x2": x2, "x3": x3, "xi": xi}


def K_inf_param(s: float) -> Dict[str, float]:
    """Exact root-free parametric curve for K_max^(inf)(A), s in (phi^-1, 1).

    s -> phi^-1+ approaches A_K^(inf)* = 2*pi/5^(1/4); s -> 1^- approaches A -> infinity.
    """
    s = float(s)
    disc = float(np.sqrt((s * s + s - 1.0) / s))
    a = 0.5 * (s + disc)
    b = 0.5 * (s - disc)
    w1, w2, w3 = b, b / a, 1.0
    k2 = (a - b) / (a * (1.0 - b))
    K_k = _ellipk_safe(k2)
    E_k = float(ellipe(k2))
    rho = w1 + (w3 - w1) * E_k / K_k
    lam = rho * K_k / float(np.sqrt(w1 * w2 * w3 * (w3 - w1)))
    phi0 = float(np.arcsin(np.sqrt(a)))
    F0 = float(ellipkinc(phi0, k2))
    E0 = float(ellipeinc(phi0, k2))
    A = 4.0 * (E_k * F0 - K_k * E0 + K_k * float(np.sqrt(a / (1.0 - b))))

    x1 = 1.0 / (lam * w1)
    x2 = 1.0 / (lam * w2)
    x3 = 1.0 / (lam * w3)
    xi = 1.0 / (lam * rho)
    P1 = x1 + x2 + x3
    P2 = x1 * x1 + x2 * x2 + x3 * x3
    v = 0.5 * (P1 - 2.0 * xi)
    K = float(0.75 * A * (P1 * P1 + 2.0 * P2) / v)
    T3 = 0.25 * (P1 * P1 + 2.0 * P2 - 4.0 * xi * P1)
    S_at_K = float(np.sqrt(A) * T3 / (v ** 1.5))
    return {"s": s, "A": A, "K": K, "S_at_K": S_at_K, "v": v, "k2": k2, "x1": x1, "x2": x2, "x3": x3, "xi": xi}


def S_inf_mp(r: mp.mpf) -> Tuple[mp.mpf, mp.mpf]:
    """Arbitrary-precision (A, S) along the N -> inf skewness branch."""
    r = mp.mpf(r)
    w1 = (r / (1 + r)) ** 2
    w2 = r ** 2
    w3 = mp.mpf(1)
    k2 = (1 - r) * (1 + r) ** 3 / (1 + 2 * r)
    Kk = mp.ellipk(k2)
    Ek = mp.ellipe(k2)
    rho = w1 + (w3 - w1) * Ek / Kk
    lam = rho * Kk / mp.sqrt(w1 * w2 * w3 * (w3 - w1))
    phi0 = mp.asin(1 / (1 + r))
    A_v = 4 * (Ek * mp.ellipf(phi0, k2) - Kk * mp.ellipe(phi0, k2) + Kk / mp.sqrt(1 + 2 * r))
    P1 = (1 / w1 + 1 / w2 + 1 / w3) / lam
    v = (P1 - 2 / (lam * rho)) / 2
    S_v = mp.sqrt(A_v) * P1 / mp.sqrt(v)
    return mp.re(A_v), mp.re(S_v)


def K_inf_mp(s: mp.mpf) -> Tuple[mp.mpf, mp.mpf]:
    """Arbitrary-precision (A, K) along the N -> inf kurtosis branch."""
    s = mp.mpf(s)
    disc = mp.sqrt((s * s + s - 1) / s)
    a_v = (s + disc) / 2
    b_v = (s - disc) / 2
    w1, w2, w3 = b_v, b_v / a_v, mp.mpf(1)
    k2 = (a_v - b_v) / (a_v * (1 - b_v))
    Kk = mp.ellipk(k2)
    Ek = mp.ellipe(k2)
    rho = w1 + (w3 - w1) * Ek / Kk
    lam = rho * Kk / mp.sqrt(w1 * w2 * w3 * (w3 - w1))
    phi0 = mp.asin(mp.sqrt(a_v))
    A_v = 4 * (Ek * mp.ellipf(phi0, k2) - Kk * mp.ellipe(phi0, k2) + Kk * mp.sqrt(a_v / (1 - b_v)))
    x1, x2, x3, xi = 1 / (lam * w1), 1 / (lam * w2), 1 / (lam * w3), 1 / (lam * rho)
    P1 = x1 + x2 + x3
    P2 = x1 ** 2 + x2 ** 2 + x3 ** 2
    v = (P1 - 2 * xi) / 2
    K_v = mp.mpf(3) / 4 * A_v * (P1 ** 2 + 2 * P2) / v
    return mp.re(A_v), mp.re(K_v)


def S_max_inf(A: float) -> float:
    """Continuum upper bound S_max^(inf)(A) in float64 across four regimes:
      - A <= A_S_INF_STAR: exact plateau 3*sqrt(2).
      - 0 < A - A_S_INF_STAR < 1e-6: exact Theorem E2 quadratic onset expansion
        (analytic truncation O((Delta A)^3) < 1e-18; float64 rounding ~5e-16).
      - A_S_INF_STAR + 1e-6 <= A <= 14: Brent inversion of the exact elliptic formula.
      - A > 14: Theorem E2 large-A asymptotic formula (rel err < 2e-5 at A=16, < 1e-13 at A=36);
        use S_inf_mp for arbitrary-precision exact evaluation at large A.
    """
    A = float(A)
    if A <= A_S_INF_STAR:
        return float(3.0 * np.sqrt(2.0))
    dA = A - A_S_INF_STAR
    if dA < 1e-6:
        return float(3.0 * np.sqrt(2.0) + C_S_ONSET_EXACT * dA * dA)
    if A > 14.0:
        cA = 1.0 / np.tanh(0.5 * A)
        return float(2.0 * np.sqrt(A) * (cA ** 1.5) + 18.0 * np.sqrt(A) * (A - 1.0) * np.exp(-2.0 * A))
    lo = float(np.log(max(5e-4, 0.5 * np.exp(-0.5 * A))))
    hi = float(np.log(1.0 - 1e-12))
    lr = brentq(lambda x: S_inf_param(float(np.exp(x)))["A"] - A, lo, hi, xtol=1e-14)
    return S_inf_param(float(np.exp(lr)))["S"]


def K_max_inf(A: float) -> float:
    """Continuum upper bound K_max^(inf)(A) in float64 across four regimes:
      - A <= A_K_INF_STAR: exact plateau 30.
      - 0 < A - A_K_INF_STAR < 1e-6: exact Theorem E2 quadratic onset expansion (avoiding float64
        cancellation in Brent bracketing near threshold).
      - A_K_INF_STAR + 1e-6 <= A <= 14: Brent inversion of the exact elliptic formula.
      - A > 14: Theorem E2 large-A asymptotic formula (rel err < 2e-5 at A=16, < 1e-13 at A=36);
        use K_inf_mp for arbitrary-precision exact evaluation at large A.
    """
    A = float(A)
    if A <= A_K_INF_STAR:
        return 30.0
    dA = A - A_K_INF_STAR
    if dA < 1e-6:
        return float(30.0 + C_K_ONSET_EXACT * dA * dA)
    if A > 14.0:
        cA = 1.0 / np.tanh(0.5 * A)
        k2 = 3.0 * A * (4.0 * cA ** 4 - 3.0 * cA ** 2 + 1.0) / cA
        return float(k2 + 96.0 * A * (3.0 * A - 3.0 - 2.0 * np.log(2.0)) * np.exp(-2.0 * A))
    # Parameterize s = 1 - exp(x) for x in [log(max(5e-4, exp(-0.5*A))), log(1 - phi_inv - 1e-12)]
    lo = float(np.log(max(5e-4, np.exp(-0.5 * A))))
    hi = float(np.log(1.0 - PHI_INV - 1e-12))
    lx = brentq(lambda x: K_inf_param(1.0 - float(np.exp(x)))["A"] - A, lo, hi, xtol=1e-14)
    return K_inf_param(1.0 - float(np.exp(lx)))["K"]


def finite_N_max_SK(N: int, A: float) -> Dict[str, float]:
    """Compute exact finite-N maxima S_max^(N)(A), K_max^(N)(A) along tilde{Z}_{N,h}.

    For N >= 3, uses the exact O(1)-in-N Akhiezer-Zolotarev elliptic parametrization in mpmath,
    eliminating Newton continuation and float64 conditioning limits at strong driving and large N.
    """
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or int(N) < 2:
        raise ValueError(f"N must be an integer >= 2, got N={N!r}.")
    N = int(N)
    A = float(A)
    if not np.isfinite(A) or A <= 0.0:
        raise ValueError(f"Affinity A must be finite and strictly positive, got A={A}.")

    dps = max(55, int(2.5 * A) + 35)
    with mp.workdps(dps):
        A_mp = mp.mpf(A)
        N_mp = mp.mpf(N)
        mu = mp.cos(mp.pi / N_mp)
        xS = mp.findroot(lambda xv: 2 * xv ** 3 - 3 * xv + mu, (mp.mpf(1), mp.mpf(2)), solver="anderson")
        xK = mp.findroot(
            lambda xv: 2 * xv ** 4 - mu * xv ** 3 - 4 * xv ** 2 + 3 * mu * xv + 1 - mu ** 2,
            (mp.mpf(1), mp.mpf(2)),
            solver="anderson",
        )
        AS_star = 2 * N_mp * mp.acosh(xS)
        AK_star = 2 * N_mp * mp.acosh(xK)

        if N == 2:
            cA = mp.coth(A_mp / 2)
            a_unif = A_mp / 2
            cu = mp.coth(a_unif / 2)
            S_val = (
                mp.sqrt(a_unif) * (3 * cu * cu - 1) / (cu ** mp.mpf("1.5"))
                if A_mp <= AS_star
                else 2 * mp.sqrt(A_mp) * (cA ** mp.mpf("1.5"))
            )
            K_val = (
                a_unif * (15 * cu - 9 / cu)
                if A_mp <= AK_star
                else 3 * A_mp * (4 * cA ** 4 - 3 * cA ** 2 + 1) / cA
            )
            return {
                "N": N,
                "A": A,
                "S_max": float(S_val),
                "K_max": float(K_val),
                "res_S": 0.0,
                "res_K": 0.0,
            }

        z0 = mp.pi * (N_mp - 1) / (2 * N_mp)
        target = A_mp / (2 * N_mp)
        z_tol = mp.mpf(10) ** (-(dps - 12))
        t_tol = mp.mpf(10) ** (-(dps - 15))

        def eval_t(t: mp.mpf) -> Tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            if t >= 0:
                em = mp.exp(-t)
                m = 1 / (1 + em)
                om = em / (1 + em)
            else:
                ep = mp.exp(t)
                m = ep / (1 + ep)
                om = 1 / (1 + ep)
            K_e = mp.ellipk(m)
            Kp_e = mp.ellipk(om)
            q = mp.exp(-mp.pi * Kp_e / K_e)
            v0 = K_e * (N_mp - 1) / N_mp
            s0 = mp.ellipfun("sn", v0, m)
            c0 = mp.ellipfun("cn", v0, m)
            d0 = mp.ellipfun("dn", v0, m)
            s02 = s0 * s0
            tau1 = mp.mpf(1)
            tau2 = mp.mpf(0)
            tau3 = -m * s02 / (d0 * d0)
            tau4 = -s02 / (c0 * c0)

            def f_u(z: mp.mpf) -> mp.mpf:
                return mp.log(mp.jtheta(1, z0 + z, q) / mp.jtheta(1, z0 - z, q)) - target

            eps = z0 / 2
            while f_u(z0 - eps) < 0:
                eps /= 100
                if eps == 0:
                    raise RuntimeError(f"Failed to bracket u0 for N={N}, A={A}, t={float(t):.3g}.")
            a_z, b_z = mp.mpf(0), z0 - eps
            for _ in range(10):
                mid = (a_z + b_z) / 2
                if f_u(mid) < 0:
                    a_z = mid
                else:
                    b_z = mid
            z = mp.findroot(f_u, (a_z, b_z), solver="anderson", tol=z_tol)
            u0 = 2 * K_e * z / mp.pi
            s_u0 = mp.ellipfun("sn", u0, m)
            tau0 = s02 / (s02 - s_u0 * s_u0)
            x1 = 1 / (tau0 - tau1)
            x2 = 1 / (tau0 - tau2)
            x3 = 1 / (tau0 - tau3)
            x4 = 1 / (tau0 - tau4)
            P1 = x1 + x2 + x3 + x4
            P2 = x1 ** 2 + x2 ** 2 + x3 ** 2 + x4 ** 2
            P3 = x1 ** 3 + x2 ** 3 + x3 ** 3 + x4 ** 3
            psiS = P1 ** 2 - 2 * P2
            psiK = P1 ** 3 - 4 * P3
            dlogH = (mp.pi / (2 * K_e)) * mp.jtheta(1, z0, q, 1) / mp.jtheta(1, z0, q)
            tau_rho1 = 1 - (s0 / (c0 * d0)) * dlogH
            xm = 1 / (tau0 - tau_rho1)
            a0 = mp.mpf(1)
            a1 = P1 / 2
            a2 = (P1 ** 2 + 2 * P2) / 8
            a3 = (P1 ** 3 + 6 * P1 * P2 + 8 * P3) / 48
            C0 = N_mp * (tau0 - tau_rho1) * mp.sqrt(x1 * x2 * x3 * x4)
            T1 = C0 * a0
            T2 = C0 * (a1 - a0 * xm) / (T1 ** 2)
            T3 = 2 * C0 * (a2 - a1 * xm) / (T1 ** 3)
            T4 = 6 * C0 * (a3 - a2 * xm) / (T1 ** 4)
            S_val = mp.sqrt(A_mp) * T3 / (T2 ** mp.mpf("1.5"))
            K_val = A_mp * T4 / (T2 ** 2)
            return psiS, psiK, S_val, K_val

        def _uniform_val(idx: int) -> mp.mpf:
            a_unif = A_mp / N_mp
            cu = mp.coth(a_unif / 2)
            if idx == 0:
                return mp.sqrt(a_unif) * (3 * cu * cu - 1) / (cu ** mp.mpf("1.5"))
            return a_unif * (15 * cu - 9 / cu)

        def _solve_branch(idx: int, label: str, A_star: mp.mpf) -> Tuple[float, float]:
            if A_mp <= A_star:
                return float(_uniform_val(idx)), 0.0
            lo_t, hi_t = mp.mpf(-10), mp.mpf(2)
            v_lo = eval_t(lo_t)[idx]
            while mp.isfinite(v_lo) and v_lo < 0:
                lo_t *= 2
                if lo_t < -200:
                    break
                v_lo = eval_t(lo_t)[idx]
            v_hi = eval_t(hi_t)[idx]
            while mp.isfinite(v_hi) and v_hi > 0:
                hi_t *= 2
                if hi_t > 500:
                    break
                v_hi = eval_t(hi_t)[idx]
            if not (mp.isfinite(v_lo) and mp.isfinite(v_hi)):
                raise RuntimeError(f"Non-finite stationary indicator for {label} at N={N}, A={A}.")
            if v_lo == 0:
                vals = eval_t(lo_t)
                return float(vals[2 + idx]), 0.0
            if v_hi == 0:
                vals = eval_t(hi_t)
                return float(vals[2 + idx]), 0.0
            if not (v_lo > 0 and v_hi < 0):
                if A_mp - A_star <= mp.mpf("1e-13"):
                    return float(_uniform_val(idx)), 0.0
                raise RuntimeError(
                    f"Failed to bracket {label} stationary point for N={N}, A={A} "
                    f"(psi({float(lo_t):.1f})={float(v_lo):.3e}, psi({float(hi_t):.1f})={float(v_hi):.3e})."
                )
            a_t, b_t = lo_t, hi_t
            for _ in range(10):
                mid = (a_t + b_t) / 2
                v_mid = eval_t(mid)[idx]
                if not mp.isfinite(v_mid):
                    raise RuntimeError(f"Non-finite midpoint for {label} at N={N}, A={A}.")
                if v_mid == 0:
                    a_t = b_t = mid
                    break
                if v_mid > 0:
                    a_t = mid
                else:
                    b_t = mid
            t_star = (
                a_t
                if a_t == b_t
                else mp.findroot(lambda tv: eval_t(tv)[idx], (a_t, b_t), solver="anderson", tol=t_tol)
            )
            vals = eval_t(t_star)
            if not (mp.isfinite(vals[2 + idx]) and mp.isfinite(vals[idx])):
                raise RuntimeError(f"Non-finite solution for {label} at N={N}, A={A}.")
            return float(vals[2 + idx]), float(abs(vals[idx]))

        S_max, res_S = _solve_branch(0, "skewness", AS_star)
        K_max, res_K = _solve_branch(1, "kurtosis", AK_star)

    return {"N": N, "A": A, "S_max": S_max, "K_max": K_max, "res_S": res_S, "res_K": res_K}


def continuum_lame_realization(N: int, A: float = 6.0) -> Dict[str, object]:
    """Construct a discrete 1-gap periodic potential (Jacobi + Doob h-transform) at N sites
    approaching the exact continuum upper-bound state S_max^(inf)(A).

    Uses a 1-gap Lamé-like potential V_j = V_0 * wp_like(j/N) directly in Hermitian tight-binding
    form (2*N - 1 parameters) OR exact discrete Zolotarev inverse Jacobi problem for moderate N,
    and checks exact convergence of (S_FPT, K_FPT) toward (S_inf, K_inf).
    """
    # Solve exact tilde{Z}_{N,h*} optimal skewness state for N (already exact 1-gap periodic potential!)
    # and reconstruct strictly positive Markov ring rates via Jacobi + Doob h-transform.
    sA = float(np.sinh(0.5 * A))
    h_grid = np.concatenate([[1.0], 1.0 + np.geomspace(1e-3, 1e4, 60)])
    curve = wz.solve_zolotarev_upper_curve(N, A, h_grid)

    def psiS(pt: Dict[str, object]) -> float:
        rn = 1.0 / (pt["alpha"] * np.abs(pt["rhos"]))
        xi = sA * float(rn[0])
        a1 = float(pt["T2"]) / xi + 1.0
        P1 = 2.0 * a1
        a2 = float(pt["T3"]) / (2.0 * xi ** 2) + a1
        P2 = 4.0 * a2 - 0.5 * P1 ** 2
        return P1 ** 2 - 2.0 * P2

    ps = [psiS(p) for p in curve]
    iS = next(i for i in range(len(ps) - 1) if ps[i] > 0.0 and ps[i + 1] < 0.0)
    grid_fine = np.concatenate([[1.0], 1.0 + np.geomspace(1e-3, curve[iS + 1]["h"] - 1.0, 20)])
    hS = brentq(
        lambda h: psiS(wz.solve_zolotarev_upper_curve(N, A, np.concatenate([[1.0], 1.0 + np.geomspace(1e-3, h - 1.0, 15)]))[-1]),
        curve[iS]["h"],
        curve[iS + 1]["h"],
        xtol=1e-9,
    )
    pt = wz.solve_zolotarev_upper_curve(N, A, np.concatenate([[1.0], 1.0 + np.geomspace(1e-3, hS - 1.0, 20)]))[-1]
    S_inf = S_max_inf(A)

    # For N <= 10, also do full periodic Jacobi + Doob h-transform to explicit positive rates!
    poly_err = None
    S_rate_err = None
    if N <= 10:
        rhos = pt["rhos"]
        alpha = pt["alpha"]
        cN = alpha * float(np.prod(-1.0 / rhos)) / N
        scale = (2.0 * cN) ** (1.0 / N)
        dP = N * np.poly(rhos * scale)
        P_tar = np.polyint(dP)
        P_tar[-1] = 2.0 * np.cosh(0.5 * A)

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

        rng = np.random.default_rng(100 + N)
        best_err = 1e9
        best_x = None
        for _ in range(25):
            x0 = rng.normal(0.0, 0.25, 2 * N - 1)
            x0[N - 1 :] = -2.0 + rng.normal(0.0, 0.25, N)
            sol = least_squares(lambda xv: jacobi_charpoly_pi2(xv) - P_tar, x0, ftol=1e-15, xtol=1e-15, gtol=1e-15)
            err = float(np.max(np.abs(sol.fun)))
            if err < best_err:
                best_err = err
                best_x = sol.x
                if err < 1e-12:
                    break
        a_vec = np.exp(best_x[: N - 1])
        a_vec = np.append(a_vec, 1.0 / np.prod(a_vec))
        b_vec = best_x[N - 1 :]
        M_mat = np.diag(b_vec) + np.diag(a_vec[:-1], 1) + np.diag(a_vec[:-1], -1)
        M_mat[0, -1] = a_vec[-1] * np.exp(0.5 * A)
        M_mat[-1, 0] = a_vec[-1] * np.exp(-0.5 * A)
        evals, evecs = np.linalg.eig(M_mat.T)
        idx0 = int(np.argmin(np.abs(evals)))
        d_vec = np.real(evecs[:, idx0])
        if d_vec[0] < 0:
            d_vec = -d_vec
        assert np.all(d_vec > 0.0), f"Non-positive Perron-Frobenius left eigenvector: {d_vec}"
        L0 = np.diag(d_vec) @ M_mat @ np.diag(1.0 / d_vec)
        kp = np.array([L0[(i + 1) % N, i] for i in range(N)])
        km = np.array([L0[i, (i + 1) % N] for i in range(N)])
        rm = wz.ring_moments_from_rates(kp, km)
        poly_err = best_err
        S_rate_err = abs(float(rm["S_FPT"]) - float(pt["S_FPT"]))

    return {
        "N": N,
        "A": A,
        "S_max_N": float(pt["S_FPT"]),
        "S_max_inf": S_inf,
        "gap_times_N2": float((S_inf - float(pt["S_FPT"])) * N * N),
        "poly_err": poly_err,
        "S_rate_err": S_rate_err,
    }


def continuum_lame_potential_fokker_planck(N: int = 40, A: float = 6.0) -> Dict[str, float]:
    """Discretize a 1D overdamped driven Brownian particle on S^1 with a smooth 3-harmonic
    periodic potential V(x) = sum_{k=1}^3 c_k cos(2*pi*k*x) and constant tilt A (via symmetric-tilt
    rates k_j^± = exp(∓(dV_j - A/N)/2)), verifying proximity to S_max^(inf)(A) and K_max^(inf)(A).
    """
    from scipy.optimize import minimize

    def eval_V_params(params: np.ndarray) -> Tuple[float, float]:
        # Smooth 3-harmonic periodic potential V(x) = sum_{k=1}^3 c_k cos(2*pi*k*x) on N sites
        # Note: FPT S and K are strictly invariant to overall time rescaling, so omit N^2 factor
        # to avoid Gp/Gm overflow and evaluate via exact 1-step lifted-chain cumulants.
        from extensions.finite_threshold_inference import exact_step_cumulants

        x = np.linspace(0.0, 1.0, N, endpoint=False)
        V = params[0] * np.cos(2 * np.pi * x) + params[1] * np.cos(4 * np.pi * x) + params[2] * np.cos(6 * np.pi * x)
        dV = np.roll(V, -1) - V
        kp = np.exp(-0.5 * (dV - A / N))
        km = np.exp(0.5 * (dV - A / N))
        cyc = np.sum(exact_step_cumulants(kp, km), axis=0)
        S_val = float(np.sqrt(A) * cyc[2] / (cyc[1] ** 1.5))
        K_val = float(A * cyc[3] / (cyc[1] ** 2))
        return S_val, K_val

    # Optimize 3-harmonic potential to maximize S_FPT (a finite-mode approximation of the 1-gap Lamé potential)
    sol_S = minimize(lambda p: -eval_V_params(p)[0], np.array([1.5, 0.5, 0.2]), method="Nelder-Mead", options={"maxiter": 400})
    S_fp, K_at_S = eval_V_params(sol_S.x)
    sol_K = minimize(lambda p: -eval_V_params(p)[1], np.array([1.5, 0.5, 0.2]), method="Nelder-Mead", options={"maxiter": 400})
    _, K_fp = eval_V_params(sol_K.x)
    return {
        "N": N,
        "A": A,
        "S_fp_3harm": S_fp,
        "S_max_inf": S_max_inf(A),
        "S_gap_to_inf": float(S_max_inf(A) - S_fp),
        "K_fp_3harm": K_fp,
        "K_max_inf": K_max_inf(A),
        "K_gap_to_inf": float(K_max_inf(A) - K_fp),
        "params_S": sol_S.x.tolist(),
    }


def verify_onset_constants_exact() -> Dict[str, object]:
    """Exact zero-residual algebraic proof (in Q and Q(sqrt(5)), zero floating-point) that:
        c_S^(inf) = 81*sqrt(2) / (32*pi^2),    c_K^(inf) = 30*(3*sqrt(5) - 5) / pi^2.
    """
    from fractions import Fraction
    import sympy as sp

    class Qsqrt:
        __slots__ = ("a", "b", "d")
        def __init__(self, a, b=0, d=5):
            self.a = Fraction(a); self.b = Fraction(b); self.d = d
        def __add__(self, o):
            o = o if isinstance(o, Qsqrt) else Qsqrt(o, 0, self.d)
            return Qsqrt(self.a + o.a, self.b + o.b, self.d)
        def __radd__(self, o): return self + o
        def __sub__(self, o):
            o = o if isinstance(o, Qsqrt) else Qsqrt(o, 0, self.d)
            return Qsqrt(self.a - o.a, self.b - o.b, self.d)
        def __rsub__(self, o): return Qsqrt(o, 0, self.d) - self
        def __neg__(self): return Qsqrt(-self.a, -self.b, self.d)
        def __mul__(self, o):
            o = o if isinstance(o, Qsqrt) else Qsqrt(o, 0, self.d)
            return Qsqrt(self.a * o.a + self.d * self.b * o.b, self.a * o.b + self.b * o.a, self.d)
        def __rmul__(self, o): return self * o
        def inv(self):
            den = self.a * self.a - self.d * self.b * self.b
            return Qsqrt(self.a / den, -self.b / den, self.d)
        def __truediv__(self, o):
            o = o if isinstance(o, Qsqrt) else Qsqrt(o, 0, self.d)
            return self * o.inv()
        def __rtruediv__(self, o): return Qsqrt(o, 0, self.d) * self.inv()
        def __eq__(self, o):
            o = o if isinstance(o, Qsqrt) else Qsqrt(o, 0, self.d)
            return self.a == o.a and self.b == o.b

    ORD = 4
    def p_add(u, v): return [u[i] + v[i] for i in range(ORD + 1)]
    def p_sub(u, v): return [u[i] - v[i] for i in range(ORD + 1)]
    def p_mul(u, v):
        z = u[0] * 0; out = [z] * (ORD + 1)
        for i in range(ORD + 1):
            for j in range(ORD + 1 - i): out[i + j] = out[i + j] + u[i] * v[j]
        return out
    def p_inv(u):
        i0 = 1 / u[0]; z = u[0] * 0; out = [i0] + [z] * ORD
        for n in range(1, ORD + 1):
            s = z
            for k in range(1, n + 1): s = s + u[k] * out[n - k]
            out[n] = -i0 * s
        return out
    def p_div(u, v): return p_mul(u, p_inv(v))
    def p_scale(c, u): return [c * x for x in u]
    def p_sqrt_rel(u):
        one_u = u[0]; z = u[0] * 0; out = [one_u] + [z] * ORD
        for n in range(1, ORD + 1):
            rem = u[n]
            for k in range(1, n): rem = rem - out[k] * out[n - k]
            out[n] = rem / 2
        return out
    def p_pow(u, n):
        res = [u[0] * 0 + 1] + [u[0] * 0] * ORD
        for _ in range(n): res = p_mul(res, u)
        return res

    ks_c = [Fraction(1) if n == 0 else Fraction(int(sp.factorial2(2 * n - 1)), int(sp.factorial2(2 * n))) ** 2 for n in range(ORD + 1)]
    es_c = [Fraction(1) if n == 0 else -Fraction(int(sp.factorial2(2 * n - 1)), int(sp.factorial2(2 * n))) ** 2 / (2 * n - 1) for n in range(ORD + 1)]
    fs_c = [Fraction(1) if n == 0 else Fraction(int(sp.factorial2(2 * n - 1)), int(sp.factorial2(2 * n))) for n in range(ORD + 1)]
    ep_c = [Fraction(1) if n == 0 else -Fraction(int(sp.factorial2(2 * n - 1)), int(sp.factorial2(2 * n))) / (2 * n - 1) for n in range(ORD + 1)]

    I_osc_poly = [[]]
    for j in range(1, ORD + 1):
        al = [Fraction(0)] * j; al[j - 1] = Fraction(-1, 2 * j)
        for k in range(j - 1, 0, -1): al[k - 1] = al[k] * Fraction(2 * k + 1, 2 * k)
        I_osc_poly.append(al)

    def eval_A_over_sq(y_ps, k2_ps, sq_ratio_ps):
        z = y_ps[0] * 0; one_u = [z + 1] + [z] * ORD; y0 = y_ps[0]
        R_ps = p_sqrt_rel(p_mul(p_scale(1 / y0, y_ps), p_scale(1 / (1 - y0), p_sub(one_u, y_ps))))
        I_osc_div = [[z] * (ORD + 1)]
        for j in range(1, ORD + 1):
            Pj = [z] * (ORD + 1); yk = one_u
            for k in range(j):
                Pj = p_add(Pj, p_scale(I_osc_poly[j][k], yk))
                yk = p_mul(yk, y_ps)
            I_osc_div.append(p_mul(R_ps, Pj))
        EFKE_div = [z] * (ORD + 1); k2p = one_u
        for n in range(1, ORD + 1):
            k2p = p_mul(k2p, k2_ps); cn = [z] * (ORD + 1)
            for j in range(n + 1):
                w = es_c[n - j] * fs_c[j] - ks_c[n - j] * ep_c[j]
                cn = p_add(cn, p_scale(w, I_osc_div[j]))
            EFKE_div = p_add(EFKE_div, p_mul(cn, k2p))
        Kn = [z] * (ORD + 1); En = [z] * (ORD + 1); k2p = one_u
        for n in range(ORD + 1):
            Kn = p_add(Kn, p_scale(ks_c[n], k2p))
            En = p_add(En, p_scale(es_c[n], k2p))
            k2p = p_mul(k2p, k2_ps)
        return p_add(EFKE_div, p_mul(Kn, sq_ratio_ps)), Kn, En

    # 1. Exact proof for S in Q
    r_ps = [Fraction(1), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)]
    one_q = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
    one_p_r = p_add(one_q, r_ps); one_m_r = p_sub(one_q, r_ps); one_p_2r = p_add(one_q, p_scale(2, r_ps))
    w1_S = p_pow(p_div(r_ps, one_p_r), 2); w2_S = p_mul(r_ps, r_ps)
    k2_S = p_div(p_mul(one_m_r, p_pow(one_p_r, 3)), one_p_2r)
    y_S = p_inv(p_mul(one_p_r, one_p_r))
    sq_rat_S = p_scale(Fraction(4, 3), p_inv(p_sqrt_rel(p_scale(Fraction(1, 3), one_p_2r))))
    A_div_S, Kn_S, En_S = eval_A_over_sq(y_S, k2_S, sq_rat_S)
    rho_S = p_add(w1_S, p_mul(p_sub(one_q, w1_S), p_div(En_S, Kn_S)))
    P1_S = p_add(p_add(p_inv(w1_S), p_inv(w2_S)), one_q)
    lam_div_K = p_div(p_mul(Kn_S, rho_S), p_sqrt_rel(p_scale(Fraction(16, 3), p_mul(w1_S, p_mul(w2_S, p_sub(one_q, w1_S))))))
    S2_ex = p_scale(Fraction(3, 2), p_div(p_mul(A_div_S, p_mul(P1_S, P1_S)), p_mul(lam_div_K, p_sub(P1_S, p_scale(2, p_inv(rho_S))))))
    cS_rat = S2_ex[4] / (9 * A_div_S[2] ** 2)
    assert A_div_S[0] == Fraction(4, 3) and A_div_S[1] == 0
    assert S2_ex == [Fraction(18), Fraction(0), Fraction(0), Fraction(0), Fraction(9, 8)]
    assert cS_rat == Fraction(81, 32)

    # 2. Exact proof for K in Q(sqrt(5))
    phi_i = Qsqrt(-Fraction(1, 2), Fraction(1, 2), 5)
    one5 = [Qsqrt(1), Qsqrt(0), Qsqrt(0), Qsqrt(0), Qsqrt(0)]; z5 = Qsqrt(0)
    c2_s = phi_i / (2 * phi_i + 1)
    c4_s = (c2_s - c2_s * c2_s) / (2 * phi_i + 1)
    s_ps = [phi_i, z5, c2_s, z5, c4_s]
    t_ps = [z5, Qsqrt(1), z5, z5, z5]
    a_ps = p_scale(Qsqrt(Fraction(1, 2)), p_add(s_ps, t_ps))
    b_ps = p_scale(Qsqrt(Fraction(1, 2)), p_sub(s_ps, t_ps))
    k2_K = p_div(t_ps, p_mul(a_ps, p_sub(one5, b_ps)))
    c_1m = 1 - phi_i / 2
    sq_rat_K = p_scale(1 / c_1m, p_div(p_sqrt_rel(p_scale(1 / a_ps[0], a_ps)), p_sqrt_rel(p_scale(1 / (1 - b_ps[0]), p_sub(one5, b_ps)))))
    A_div_K, Kn_K, En_K = eval_A_over_sq(a_ps, k2_K, sq_rat_K)
    s0_sq = a_ps[0] * (1 - a_ps[0])
    rho_K = p_add(b_ps, p_mul(p_sub(one5, b_ps), p_div(En_K, Kn_K)))
    lam_fac_nob = p_div(p_mul(Kn_K, p_mul(rho_K, p_sqrt_rel(p_scale(1 / a_ps[0], a_ps)))), p_sqrt_rel(p_scale(1 / (1 - b_ps[0]), p_sub(one5, b_ps))))
    A_over_lamb = p_scale(4 * c_1m, p_div(A_div_K, lam_fac_nob))
    P1_K = p_add(one5, s_ps)
    P2_K = p_add(one5, p_add(p_mul(a_ps, a_ps), p_mul(b_ps, b_ps)))
    K_ex = p_scale(Fraction(3, 2), p_mul(A_over_lamb, p_div(p_add(p_mul(P1_K, P1_K), p_scale(2, P2_K)), p_sub(P1_K, p_scale(2, p_div(b_ps, rho_K))))))
    cK_coeff = K_ex[4] / (4 * s0_sq * A_div_K[2] * A_div_K[2])
    assert A_div_K[1] == 0 and A_div_K[3] == 0
    assert K_ex == [Qsqrt(30), z5, z5, z5, Qsqrt(15)]
    assert cK_coeff == Qsqrt(-150, 90, 5)

    return {
        "S2_series_1_minus_eps": "18 + (9/8)*eps^4 + O(eps^5)",
        "A_S_over_sqrt3pi_half": [str(x) for x in A_div_S],
        "c_S_exact_formula": "81*sqrt(2) / (32*pi^2)",
        "K_series_t": "30 + 15*t^4 + O(t^5)",
        "c_K_exact_formula": "30*(3*sqrt(5) - 5) / pi^2",
        "zero_residual_exact_algebra": True,
    }


def high_precision_constants_audit() -> Dict[str, object]:
    """Run exact zero-residual algebraic proof plus 100-digit mpmath audits."""
    alg_proof = verify_onset_constants_exact()
    mp.mp.dps = 100
    A_S0 = 2 * mp.pi / mp.sqrt(3)
    A_K0 = 2 * mp.pi / (mp.mpf(5) ** (mp.mpf(1) / 4))
    cS_ex = 81 * mp.sqrt(2) / (32 * mp.pi ** 2)
    cK_ex = 30 * (3 * mp.sqrt(5) - 5) / (mp.pi ** 2)

    AS_e, SS_e = S_inf_mp(1 - mp.mpf("1e-10"))
    cS_num = (SS_e - 3 * mp.sqrt(2)) / (AS_e - A_S0) ** 2
    cS_err = float(abs(cS_num - cS_ex))

    phi_i = (mp.sqrt(5) - 1) / 2
    AK_e, KK_e = K_inf_mp(phi_i + mp.mpf("1e-30"))
    cK_num = (KK_e - 30) / (AK_e - A_K0) ** 2
    cK_err = float(abs(cK_num - cK_ex))

    large_A_rows = []
    for Av in [16, 20, 24, 30, 36]:
        # S bisection in log(r)
        lo, hi = mp.log(mp.exp(-mp.mpf(Av) / 2)), mp.log(4 * mp.exp(-mp.mpf(Av) / 2))
        for _ in range(220):
            mid = (lo + hi) / 2
            if S_inf_mp(mp.exp(mid))[0] < Av:
                hi = mid
            else:
                lo = mid
        _, Ss = S_inf_mp(mp.exp((lo + hi) / 2))
        cA = 1 / mp.tanh(mp.mpf(Av) / 2)
        s2 = 2 * mp.sqrt(Av) * cA ** (mp.mpf(3) / 2)
        yS = (Ss - s2) / (mp.sqrt(Av) * mp.exp(-2 * Av))
        yS_asy = 18 * (Av - 1)

        # K bisection in log(1 - s)
        lo, hi = mp.log(mp.exp(-mp.mpf(Av) / 2)), mp.log(8 * mp.exp(-mp.mpf(Av) / 2))
        for _ in range(220):
            mid = (lo + hi) / 2
            if K_inf_mp(1 - mp.exp(mid))[0] < Av:
                hi = mid
            else:
                lo = mid
        _, Kk = K_inf_mp(1 - mp.exp((lo + hi) / 2))
        k2 = 3 * Av * (4 * cA ** 4 - 3 * cA ** 2 + 1) / cA
        yK = (Kk - k2) / (mp.mpf(Av) * mp.exp(-2 * Av))
        yK_asy = 288 * Av - 288 - 192 * mp.log(2)

        large_A_rows.append({
            "A": Av,
            "S_excess_scaled": float(yS),
            "S_asy_scaled": float(yS_asy),
            "S_rel_err": float(abs(yS - yS_asy) / abs(yS_asy)),
            "K_excess_scaled": float(yK),
            "K_asy_scaled": float(yK_asy),
            "K_rel_err": float(abs(yK - yK_asy) / abs(yK_asy)),
        })

    return {
        "exact_algebraic_proof": alg_proof,
        "c_S_onset_exact": float(cS_ex),
        "c_S_onset_mp_err": cS_err,
        "c_K_onset_exact": float(cK_ex),
        "c_K_onset_mp_err": cK_err,
        "large_A_rows": large_A_rows,
    }


if __name__ == "__main__":
    print("A_S^(inf)* =", A_S_INF_STAR, "A_K^(inf)* =", A_K_INF_STAR)
    print("S_max^(inf)(6) =", S_max_inf(6.0), "K_max^(inf)(6) =", K_max_inf(6.0))
    print("High-precision audit:", high_precision_constants_audit())
