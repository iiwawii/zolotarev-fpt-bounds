"""Exact Zolotarev extremal polynomial solver and Vandermonde KKT validator
for the General-N Wampler-Barato Skewness and Kurtosis Conjectures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

# Precompute 24-point Gauss-Legendre rule on [0, 1] for exact, cancellation-free
# integration of degree <= 47 polynomials segment-by-segment.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_GL_U = 0.5 * (_GL_X + 1.0)
_GL_WU = 0.5 * _GL_W


def s_1stage(a: float) -> float:
    """Exact scaled FPT skewness for a 1-stage biased walk with affinity a > 0."""
    c = 1.0 / np.tanh(a / 2.0)
    return float(np.sqrt(a) * (3.0 * c * c - 1.0) / (c ** 1.5))


def k_1stage(a: float) -> float:
    """Exact scaled FPT kurtosis for a 1-stage biased walk with affinity a > 0."""
    c = 1.0 / np.tanh(a / 2.0)
    return float(a * (15.0 * c - 9.0 / c))


def v_uniform(n: int, A: float) -> float:
    """Scaled FPT variance T_2 for a uniform n-state ring with affinity A."""
    return float((1.0 / n) / np.tanh(A / (2.0 * n)))


def _eval_Q_segments_and_grad(rhos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Given critical points 0 > rhos[0] > rhos[1] > ... > rhos[m-1], with rhos[0] = -1,
    compute Q(rhos[i]) for i=0..m-1 where Q(t) = int_0^t prod_{j=0}^{m-1} (1 - s/rhos[j]) ds,
    and the Jacobian J[i, k] = d(Q(rhos[i])) / d(rhos[k]) for i=0..m-1, k=1..m-1.
    Note: because Q'(rhos[i]) = 0, d(Q(rhos[i]))/drhos[i] = partial Q / partial rhos[i] at t=rhos[i].
    """
    m = len(rhos)
    # Segments: [0, rhos[0]], [rhos[0], rhos[1]], ..., [rhos[m-2], rhos[m-1]]
    pts = np.concatenate([[0.0], rhos])
    Q_vals = np.zeros(m, dtype=np.float64)
    J = np.zeros((m, max(0, m - 1)), dtype=np.float64)

    # Accumulate integral and parameter derivatives segment by segment
    cur_Q = 0.0
    cur_dQ = np.zeros(max(0, m - 1), dtype=np.float64)

    for seg in range(m):
        a = pts[seg]
        b = pts[seg + 1]
        h_seg = b - a
        s_nodes = a + h_seg * _GL_U  # shape (G,)
        w_nodes = h_seg * _GL_WU     # shape (G,)

        # Factors F[q, j] = 1 - s_nodes[q] / rhos[j]
        F = 1.0 - s_nodes[:, None] / rhos[None, :]  # (G, m)
        prod_all = np.prod(F, axis=1)  # (G,)

        seg_val = float(np.sum(w_nodes * prod_all))
        cur_Q += seg_val
        Q_vals[seg] = cur_Q

        # Derivative wrt rhos[k] (k >= 1):
        # 1) Endpoint shift only contributes if seg+1 == k or seg == k? Wait:
        #    At endpoint b = rhos[seg], integrand Q'(b) = 0 (since b is a root of Q')!
        #    At endpoint a = rhos[seg-1] (for seg >= 1), integrand Q'(a) = 0 too!
        #    So endpoint derivatives vanish identically for ALL internal segments!
        # 2) Integrand derivative wrt rhos[k]: dF[q, k]/drhos[k] = s_nodes[q] / rhos[k]^2.
        if m > 1:
            # Leave-one-out products safely even if some F[q, k] is near zero
            for k in range(1, m):
                other = np.prod(np.delete(F, k, axis=1), axis=1)
                dFk = s_nodes / (rhos[k] ** 2)
                cur_dQ[k - 1] += float(np.sum(w_nodes * other * dFk))
            J[seg, :] = cur_dQ

    return Q_vals, J


def _moments_from_rhos_alpha(rhos: np.ndarray, alpha: float, A: float) -> Dict[str, object]:
    """Compute u2, u3, u4, T2, T3, T4, S_FPT, K_FPT from (rhos, alpha, A)."""
    r_inv = -1.0 / rhos  # positive numbers
    e1 = float(np.sum(r_inv))
    # Pairwise and triple elementary symmetric sums without overflow/cancellation
    e2 = float(0.5 * (e1 ** 2 - np.sum(r_inv ** 2)))
    s3 = float(np.sum(r_inv ** 3))
    e3 = float((e1 ** 3 - 3.0 * e1 * np.sum(r_inv ** 2) + 2.0 * s3) / 6.0)

    sA = float(np.sinh(A / 2.0))
    fac = sA / alpha
    u2 = (e1 / 2.0) * fac
    u3 = (e2 / 3.0) * (fac ** 2)
    u4 = (e3 / 4.0) * (fac ** 3)

    cth = 1.0 / np.tanh(A / 2.0)
    f2 = cth
    f3 = 3.0 * cth * cth - 1.0
    f4 = 15.0 * (cth ** 3) - 9.0 * cth

    T2 = f2 - 2.0 * u2
    T3 = f3 - 6.0 * f2 * u2 + 6.0 * u3
    T4 = f4 - 12.0 * f3 * u2 + 12.0 * f2 * (u2 * u2 + 2.0 * u3) - 24.0 * u4

    S_FPT = float(np.sqrt(A) * T3 / (T2 ** 1.5)) if T2 > 0 else float("nan")
    K_FPT = float(A * T4 / (T2 ** 2)) if T2 > 0 else float("nan")
    return {
        "u2": u2,
        "u3": u3,
        "u4": u4,
        "T2": T2,
        "T3": T3,
        "T4": T4,
        "S_FPT": S_FPT,
        "K_FPT": K_FPT,
        "cu3_minus_u4": cth * u3 - u4,
    }


def eval_R_at_t(rhos: np.ndarray, alpha: float, A: float, t: float) -> float:
    """Evaluate R(t) = cosh(A/2) + alpha * Q(t) accurately via segments if t < 0."""
    cA = float(np.cosh(A / 2.0))
    if t == 0.0:
        return cA
    # Split [0, t] at any rhos lying strictly between 0 and t
    if t < 0:
        inner = [float(r) for r in rhos if r > t]
        pts = [0.0] + inner + [float(t)]
    else:
        pts = [0.0, float(t)]
    Q_val = 0.0
    for idx in range(len(pts) - 1):
        a, b = pts[idx], pts[idx + 1]
        h_seg = b - a
        s_nodes = a + h_seg * _GL_U
        w_nodes = h_seg * _GL_WU
        F = 1.0 - s_nodes[:, None] / rhos[None, :]
        Q_val += float(np.sum(w_nodes * np.prod(F, axis=1)))
    return cA + alpha * Q_val


def _chebyshev_init_rhos(N: int, A: float) -> np.ndarray:
    """Exact critical points for uniform N-ring (Chebyshev T_N) normalized so rhos[0] = -1."""
    ca = np.cosh(A / (2.0 * N))
    js = np.arange(1, N, dtype=np.float64)
    raw = -(ca - np.cos(js * np.pi / N))
    return raw / abs(raw[0])


def _newton_step_lower(rhos: np.ndarray, A: float, h: float, max_iter: int = 30) -> Tuple[np.ndarray, float, float]:
    """Damped Newton-Raphson for Z_{m, h} given initial guess rhos (length m, rhos[0]=-1)."""
    m = len(rhos)
    cA = float(np.cosh(A / 2.0))
    if m == 1:
        Q_vals, _ = _eval_Q_segments_and_grad(rhos)
        alpha = (cA + h) / (-Q_vals[0])
        res = abs((cA + alpha * Q_vals[0]) - (-h))
        return rhos, alpha, res

    # Unknowns: y_k = log(rhos[k-1] - rhos[k]) for k = 1..m-1 (guarantees strict ordering!)
    gaps = rhos[:-1] - rhos[1:]
    y = np.log(np.maximum(gaps, 1e-12))

    target_inner = np.array([(-1.0) ** (j + 1) for j in range(1, m - 1)], dtype=np.float64)
    log_h = np.log(h)

    def unpack(y_vec: np.ndarray) -> np.ndarray:
        g = np.exp(np.clip(y_vec, -40.0, 40.0))
        out = np.empty(m, dtype=np.float64)
        out[0] = -1.0
        for k in range(1, m):
            out[k] = out[k - 1] - g[k - 1]
        return out

    def residual_and_jac(y_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r_cur = unpack(y_vec)
        Q_vals, JQ = _eval_Q_segments_and_grad(r_cur)
        # alpha fixed by R(rhos[0]) = -1 -> alpha = (cA + 1) / (-Q_vals[0])
        q0 = Q_vals[0]
        alpha = (cA + 1.0) / (-q0)
        # d(alpha)/d(r_l) = alpha * (-JQ[0, l-1] / q0)
        d_alpha_dr = alpha * (-JQ[0, :] / q0)  # length m-1

        R_vals = cA + alpha * Q_vals[1:]  # j = 1..m-1 (indices 1..m-1 of rhos)
        # dR_j / d(r_l) = d_alpha_dr[l-1]*Q_vals[j] + alpha*JQ[j, l-1]
        dR_dr = np.outer(Q_vals[1:], d_alpha_dr) + alpha * JQ[1:, :]  # (m-1, m-1)

        F_vec = np.empty(m - 1, dtype=np.float64)
        JF_r = np.empty((m - 1, m - 1), dtype=np.float64)

        if m > 2:
            F_vec[:-1] = R_vals[:-1] - target_inner
            JF_r[:-1, :] = dR_dr[:-1, :]

        # Last equation: sign = (-1)^m, so sign * R(rhos[m-1]) = h
        sgn = (-1.0) ** m
        signed_last = sgn * R_vals[-1]
        if signed_last <= 0.0:
            # Fallback linear residual if sign flipped during trial step
            F_vec[-1] = signed_last - h
            JF_r[-1, :] = sgn * dR_dr[-1, :]
        else:
            F_vec[-1] = np.log(signed_last) - log_h
            JF_r[-1, :] = (1.0 / signed_last) * (sgn * dR_dr[-1, :])

        # Chain rule from r_cur[1:] to y: dr_i / dy_a = -exp(y_a) if a <= i-1 else 0
        # Actually r_i = -1 - sum_{a=0}^{i-1} exp(y_a), so dr_{l+1}/dy_a = -g[a] for a <= l
        g = np.exp(np.clip(y_vec, -40.0, 40.0))
        M_ry = np.tril(np.ones((m - 1, m - 1))) * (-g[None, :])
        JF_y = JF_r @ M_ry
        return F_vec, JF_y, r_cur, alpha

    for _it in range(max_iter):
        F_vec, JF_y, r_cur, alpha = residual_and_jac(y)
        err = float(np.max(np.abs(F_vec)))
        if err < 1e-13:
            return r_cur, alpha, err
        try:
            step = np.linalg.solve(JF_y, -F_vec)
        except np.linalg.LinAlgError:
            step, _, _, _ = np.linalg.lstsq(JF_y, -F_vec, rcond=None)
        # Backtracking line search
        lam_step = 1.0
        accepted = False
        for _ls in range(20):
            y_try = y + lam_step * step
            F_try, _, _, _ = residual_and_jac(y_try)
            if float(np.max(np.abs(F_try))) < err * (1.0 - 1e-4 * lam_step) or float(np.linalg.norm(F_try)) < float(np.linalg.norm(F_vec)):
                y = y_try
                accepted = True
                break
            lam_step *= 0.5
        if not accepted:
            y = y + 0.1 * lam_step * step

    F_vec, _, r_cur, alpha = residual_and_jac(y)
    return r_cur, alpha, float(np.max(np.abs(F_vec)))


def solve_zolotarev_lower_curve(
    m: int,
    A: float,
    h_grid: Sequence[float],
) -> List[Dict[str, object]]:
    """Solve Z_{m, h} along a monotone increasing h_grid starting near h=1 via continuation."""
    N = m + 1
    rhos = _chebyshev_init_rhos(N, A)
    out: List[Dict[str, object]] = []
    for h in h_grid:
        rhos, alpha, res = _newton_step_lower(rhos, A, float(h))
        mom = _moments_from_rhos_alpha(rhos, alpha, A)
        out.append({
            "m": m,
            "A": float(A),
            "h": float(h),
            "rhos": rhos.copy(),
            "alpha": float(alpha),
            "residual": float(res),
            **mom,
        })
    return out


def solve_zolotarev_lower_by_inv_rhom(
    m: int,
    A: float,
    n_pts: int = 80,
    s_min: float = 1e-8,
) -> List[Dict[str, object]]:
    """Trace Z_{m, h} from h=1 (uniform (m+1)-ring) all the way to h -> inf (uniform m-ring)
    by parameterizing by s_m = 1/|rho_m| down to s_min (for m >= 2) or h up to 1e10 (for m == 1).
    """
    N = m + 1
    if m == 1:
        h_grid = np.concatenate([[1.0], 1.0 + np.geomspace(1e-6, 1e9, n_pts - 1)])
        return solve_zolotarev_lower_curve(1, A, h_grid)

    rhos0 = _chebyshev_init_rhos(N, A)
    s0 = 1.0 / abs(float(rhos0[-1]))
    # Dense near s0 (h near 1) and near s_min (h -> inf)
    u_grid = np.linspace(0.0, 1.0, n_pts)
    # Blend geomspace from s0 to s_min with cluster near s0
    s_half1 = s0 - np.geomspace(1e-10 * s0, 0.5 * s0, n_pts // 2)
    s_half2 = np.geomspace(0.5 * s0, s_min, n_pts - n_pts // 2 + 1)
    s_grid = np.concatenate([[s0], s_half1[1:], s_half2[1:]])

    cA = float(np.cosh(A / 2.0))
    out: List[Dict[str, object]] = []

    if m == 2:
        for s_val in s_grid:
            rhos = np.array([-1.0, -1.0 / s_val], dtype=np.float64)
            Q_vals, _ = _eval_Q_segments_and_grad(rhos)
            alpha = (cA + 1.0) / (-Q_vals[0])
            h_val = float(cA + alpha * Q_vals[1])
            mom = _moments_from_rhos_alpha(rhos, alpha, A)
            out.append({
                "m": m,
                "A": float(A),
                "h": h_val,
                "s_m": float(s_val),
                "rhos": rhos,
                "alpha": float(alpha),
                "residual": 0.0,
                **mom,
            })
        return out

    # For m >= 3: unknowns are rhos[1..m-2] (m-2 variables), with rhos[0]=-1 and rhos[m-1]=-1/s_val fixed.
    # Parameterize rhos[1..m-2] in (-1/s_val, -1) using unconstrained stick-breaking or log-gaps?
    # Wait: total span is L = -1 - (-1/s_val) = 1/s_val - 1 > 0.
    # Use softmax fractions of the total span L so ordering -1 > rho_2 > ... > rho_{m-1} > -1/s_val is guaranteed!
    cur_rhos = rhos0.copy()
    targets = np.array([(-1.0) ** (j + 1) for j in range(1, m - 1)], dtype=np.float64)

    for s_val in s_grid:
        r_last = -1.0 / s_val
        span = (-1.0) - r_last
        # Initialize logits z[0..m-2] from gaps of cur_rhos (clamped inside (r_last, -1))
        inner = np.clip(cur_rhos[1:-1], r_last + 1e-12 * span, -1.0 - 1e-12 * span)
        pts_init = np.concatenate([[-1.0], inner, [r_last]])
        gaps_init = np.maximum(pts_init[:-1] - pts_init[1:], 1e-12 * span)
        # m-1 gaps summing to span; set z = log(gaps / gaps[-1]) (m-2 free vars, last logit = 0)
        z = np.log(gaps_init[:-1] / gaps_init[-1])

        def unpack_z(z_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ez = np.exp(np.clip(z_vec, -35.0, 35.0))
            denom = 1.0 + float(np.sum(ez))
            probs = np.append(ez, 1.0) / denom  # length m-1, sums to 1
            gaps = span * probs
            r_out = np.empty(m, dtype=np.float64)
            r_out[0] = -1.0
            for k in range(1, m - 1):
                r_out[k] = r_out[k - 1] - gaps[k - 1]
            r_out[m - 1] = r_last
            return r_out, probs

        def res_jac_z(z_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            r_cur, probs = unpack_z(z_vec)
            Q_vals, JQ = _eval_Q_segments_and_grad(r_cur)
            q0 = Q_vals[0]
            alpha = (cA + 1.0) / (-q0)
            # JQ has columns for r_cur[1..m-1]; we only vary r_cur[1..m-2] (first m-2 cols)
            JQ_sub = JQ[:, : m - 2]
            d_alpha_dr = alpha * (-JQ_sub[0, :] / q0)
            R_mid = cA + alpha * Q_vals[1 : m - 1]
            dR_dr = np.outer(Q_vals[1 : m - 1], d_alpha_dr) + alpha * JQ_sub[1 : m - 1, :]
            F_vec = R_mid - targets

            # dr_i / d(gap_a) = -1 if a <= i-1 else 0; d(gap_a) / dz_b = span * p_a * (delta_{ab} - p_b)
            # So d(r[1..m-2]) / dz_b:
            # r_i = -1 - span * sum_{a=0}^{i-1} p_a => dr_i / dz_b = -span * p_b * (1_{b <= i-1} - sum_{a=0}^{i-1} p_a)
            cum_p = np.cumsum(probs[:-1])  # length m-2, cum_p[i-1] = sum_{a=0}^{i-1} p_a
            M_rz = np.empty((m - 2, m - 2), dtype=np.float64)
            for i_idx in range(m - 2):
                for b_idx in range(m - 2):
                    ind = 1.0 if b_idx <= i_idx else 0.0
                    M_rz[i_idx, b_idx] = -span * probs[b_idx] * (ind - cum_p[i_idx])
            JF_z = dR_dr @ M_rz
            return F_vec, JF_z, r_cur, alpha

        for _it in range(30):
            F_vec, JF_z, r_cur, alpha = res_jac_z(z)
            err = float(np.max(np.abs(F_vec)))
            if err < 1e-13:
                break
            try:
                step = np.linalg.solve(JF_z, -F_vec)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(JF_z, -F_vec, rcond=None)
            lam_s = 1.0
            for _ls in range(20):
                z_try = z + lam_s * step
                F_try, _, _, _ = res_jac_z(z_try)
                if float(np.max(np.abs(F_try))) < err:
                    z = z_try
                    break
                lam_s *= 0.5
            else:
                z = z + 0.1 * lam_s * step

        F_vec, _, r_cur, alpha = res_jac_z(z)
        cur_rhos = r_cur
        Q_vals, _ = _eval_Q_segments_and_grad(r_cur)
        h_val = float(((-1.0) ** m) * (cA + alpha * Q_vals[-1]))
        mom = _moments_from_rhos_alpha(r_cur, alpha, A)
        out.append({
            "m": m,
            "A": float(A),
            "h": h_val,
            "s_m": float(s_val),
            "rhos": r_cur.copy(),
            "alpha": float(alpha),
            "residual": float(np.max(np.abs(F_vec))),
            **mom,
        })
    return out


def solve_zolotarev_lower(m: int, A: float, h: float) -> Dict[str, object]:
    """Solve single point Z_{m, h} via short log-continuation from h=1."""
    if h <= 1.0:
        h = 1.0
    if m == 1 or h <= 1.5:
        grid = [float(h)]
    else:
        n_steps = max(5, int(np.ceil(np.log10(h) * 6)))
        grid = np.geomspace(1.0 + 1e-6, float(h), n_steps).tolist()
    return solve_zolotarev_lower_curve(m, A, grid)[-1]


def solve_zolotarev_upper_curve(
    N: int,
    A: float,
    h_grid: Sequence[float],
) -> List[Dict[str, object]]:
    """Solve upper Zolotarev polynomial tilde{Z}_{N, h} (j0 = 1: R(rho_1) = -h,
    (-1)^j R(rho_j) = 1 for j = 2..N-1) along increasing h_grid via continuation.
    """
    m = N - 1
    rhos = _chebyshev_init_rhos(N, A)
    cA = float(np.cosh(A / 2.0))
    out: List[Dict[str, object]] = []

    if m == 1:
        return solve_zolotarev_lower_curve(1, A, h_grid)

    gaps = rhos[:-1] - rhos[1:]
    y = np.log(np.maximum(gaps, 1e-12))
    targets_j2_up = np.array([(-1.0) ** (j + 1) for j in range(1, m)], dtype=np.float64)

    def unpack(y_vec: np.ndarray) -> np.ndarray:
        g = np.exp(np.clip(y_vec, -40.0, 40.0))
        out_r = np.empty(m, dtype=np.float64)
        out_r[0] = -1.0
        for k in range(1, m):
            out_r[k] = out_r[k - 1] - g[k - 1]
        return out_r

    for h in h_grid:
        h = float(h)

        def res_jac(y_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            r_cur = unpack(y_vec)
            Q_vals, JQ = _eval_Q_segments_and_grad(r_cur)
            # alpha fixed by R(rhos[0]) = -h => alpha = (cA + h) / (-Q_vals[0])
            q0 = Q_vals[0]
            alpha = (cA + h) / (-q0)
            d_alpha_dr = alpha * (-JQ[0, :] / q0)
            R_vals = cA + alpha * Q_vals[1:]
            dR_dr = np.outer(Q_vals[1:], d_alpha_dr) + alpha * JQ[1:, :]
            F_vec = R_vals - targets_j2_up
            g = np.exp(np.clip(y_vec, -40.0, 40.0))
            M_ry = np.tril(np.ones((m - 1, m - 1))) * (-g[None, :])
            JF_y = dR_dr @ M_ry
            return F_vec, JF_y, r_cur, alpha

        for _it in range(30):
            F_vec, JF_y, r_cur, alpha = res_jac(y)
            err = float(np.max(np.abs(F_vec)))
            if err < 1e-13:
                break
            try:
                step = np.linalg.solve(JF_y, -F_vec)
            except np.linalg.LinAlgError:
                step, _, _, _ = np.linalg.lstsq(JF_y, -F_vec, rcond=None)
            lam_s = 1.0
            for _ls in range(20):
                y_try = y + lam_s * step
                F_try, _, _, _ = res_jac(y_try)
                if float(np.max(np.abs(F_try))) < err:
                    y = y_try
                    break
                lam_s *= 0.5
            else:
                y = y + 0.1 * lam_s * step
        F_vec, _, r_cur, alpha = res_jac(y)
        mom = _moments_from_rhos_alpha(r_cur, alpha, A)
        out.append({
            "N": N,
            "A": float(A),
            "h": h,
            "rhos": r_cur.copy(),
            "alpha": float(alpha),
            "residual": float(np.max(np.abs(F_vec))),
            **mom,
        })
    return out


def find_four_band_edges(rhos: np.ndarray, alpha: float, A: float) -> Tuple[float, float, float, float]:
    """Find the 4 simple roots -lambda_1 > -lambda_2 > -lambda_3 > -lambda_4 of Z_{m,h}(t)^2 - 1 = 0."""
    m = len(rhos)
    sgn_m = (-1.0) ** m

    def bisect_root(fn, lo: float, hi: float) -> float:
        flo = fn(lo)
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            fmid = fn(mid)
            if fmid == 0.0:
                return mid
            if (flo <= 0.0 and fmid <= 0.0) or (flo >= 0.0 and fmid >= 0.0):
                lo = mid
                flo = fmid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # 1. -lambda_1 in (rhos[0], 0): Z(0) = cosh(A/2) > 1, Z(rhos[0]) <= -1
    t1 = bisect_root(lambda t: eval_R_at_t(rhos, alpha, A, t) - 1.0, float(rhos[0]), 0.0)

    # 2. -lambda_2 between rhos[m-2] (or 0 if m==1) and rhos[m-1], where sgn_m * Z(t) = +1
    hi2 = 0.0 if m == 1 else float(rhos[m - 2])
    lo2 = float(rhos[m - 1])
    t2 = bisect_root(lambda t: sgn_m * eval_R_at_t(rhos, alpha, A, t) - 1.0, lo2, hi2)

    # 3. -lambda_3 in (-inf, rhos[m-1]), where sgn_m * Z(t) = +1
    step = abs(float(rhos[m - 1]))
    lo3 = float(rhos[m - 1]) - step
    while sgn_m * eval_R_at_t(rhos, alpha, A, lo3) > 1.0:
        step *= 2.0
        lo3 = float(rhos[m - 1]) - step
    t3 = bisect_root(lambda t: sgn_m * eval_R_at_t(rhos, alpha, A, t) - 1.0, lo3, float(rhos[m - 1]))

    # 4. -lambda_4 in (-inf, t3), where (-sgn_m) * Z(t) = +1 (i.e. sgn_m * Z(t) = -1)
    step = abs(t3)
    lo4 = t3 - step
    while sgn_m * eval_R_at_t(rhos, alpha, A, lo4) > -1.0:
        step *= 2.0
        lo4 = t3 - step
    t4 = bisect_root(lambda t: sgn_m * eval_R_at_t(rhos, alpha, A, t) + 1.0, lo4, t3)

    return -t1, -t2, -t3, -t4


def quartic_radical_T1_to_T4(lam1: float, lam2: float, lam3: float, lam4: float, rho_m_abs: float, m: int) -> Tuple[float, float, float, float]:
    """Expand g'(u) = (m+1)*(|rho_m| - u) / sqrt(prod_{a=1}^4 (lam_a - u)) around u=0
    to obtain T1, T2, T3, T4 and normalize by T1=1: returns (T1_raw, T2/T1^2, T3/T1^3, T4/T1^4).
    """
    # Let S_k = sum_{a=1}^4 lam_a^{-k}
    lams = np.array([lam1, lam2, lam3, lam4], dtype=np.float64)
    S1 = float(np.sum(lams ** -1))
    S2 = float(np.sum(lams ** -2))
    S3 = float(np.sum(lams ** -3))
    # prod (1 - u/lam_a)^{-1/2} = exp(1/2 * sum_{k>=1} S_k u^k / k)
    # = 1 + a1 u + a2 u^2 + a3 u^3 + ...
    c1 = 0.5 * S1
    c2 = 0.25 * S2
    c3 = (1.0 / 6.0) * S3
    a0 = 1.0
    a1 = c1
    a2 = c2 + 0.5 * c1 * c1
    a3 = c3 + c1 * c2 + (1.0 / 6.0) * (c1 ** 3)

    # Multiply by (1 - u / rho_m_abs) * C_0 where C_0 = (m+1)*rho_m_abs / sqrt(prod lam_a)
    C0 = (m + 1) * rho_m_abs / float(np.sqrt(np.prod(lams)))
    inv_rm = 1.0 / rho_m_abs
    # g'(u) = C0 * [a0 + (a1 - a0*inv_rm)*u + (a2 - a1*inv_rm)*u^2 + (a3 - a2*inv_rm)*u^3]
    # Note g(u) = T1 u + (T2/2) u^2 + (T3/6) u^3 + (T4/24) u^4 => g'(u) = T1 + T2 u + (T3/2) u^2 + (T4/6) u^3
    T1 = C0 * a0
    T2 = C0 * (a1 - a0 * inv_rm)
    T3 = 2.0 * C0 * (a2 - a1 * inv_rm)
    T4 = 6.0 * C0 * (a3 - a2 * inv_rm)
    return T1, T2 / (T1 ** 2), T3 / (T1 ** 3), T4 / (T1 ** 4)


def poly_moments_from_crit(rhos: np.ndarray, alpha: float, A: float) -> Dict[str, float]:
    return _moments_from_rhos_alpha(rhos, alpha, A)


def ring_moments_from_rates(kp: np.ndarray, km: np.ndarray) -> Dict[str, float]:
    """Compute exact (A, T2, T3, T4, S_FPT, K_FPT, u2, u3, u4) for Markov ring rates (kp, km).

    Uses the scale-invariant O(N) cyclic bidiagonal one-step Laplace recurrence (with mpmath
    fallback when local affinity barriers exceed float64 dynamic range), avoiding characteristic
    polynomial ill-conditioning across large N or extreme rate heterogeneity.
    """
    kp = np.asarray(kp, dtype=np.float64)
    km = np.asarray(km, dtype=np.float64)
    N = len(kp)
    if N < 2:
        raise ValueError(f"Ring must have at least 2 states, got N={N}.")
    if np.any(kp <= 0.0) or np.any(km <= 0.0) or not (np.all(np.isfinite(kp)) and np.all(np.isfinite(km))):
        raise ValueError("All forward and backward ring rates must be finite and strictly positive.")
    log_ratio = np.log(kp / km)
    A = float(np.sum(log_ratio))
    if A <= 0.0:
        raise ValueError(f"Cycle affinity must be strictly positive, got A={A}.")

    t_scale = float(np.exp(np.median(np.log(kp))))
    u = kp / t_scale
    v = np.roll(km / t_scale, 1)
    lam = km / kp
    max_barrier = float(np.max(np.abs(np.cumsum(-log_ratio))))

    if max_barrier > 100.0:
        import mpmath as mp

        dps = max(50, int(max_barrier / 2.3) + 30)
        with mp.workdps(dps):
            u_m = [mp.mpf(str(float(x))) for x in u]
            v_m = [mp.mpf(str(float(x))) for x in v]
            lam_m = [mp.mpf(str(float(x))) for x in lam]
            A_m = sum(mp.log(mp.mpf(str(float(kp[r]))) / mp.mpf(str(float(km[r])))) for r in range(N))
            denom_m = -mp.expm1(-A_m)
            h_m = [[mp.mpf(1)] + [mp.mpf(0)] * 4 for _ in range(N)]
            for j in range(1, 5):
                rhs_m = [mp.mpf(0)] * N
                for r in range(N):
                    rm1 = (r - 1) % N
                    conv = sum(h_m[rm1][l] * h_m[r][j - l] for l in range(1, j))
                    rhs_m[r] = -h_m[r][j - 1] + v_m[r] * conv
                alpha_m = [mp.mpf(0)] * N
                beta_m = [mp.mpf(0)] * N
                alpha_m[0] = rhs_m[0]
                beta_m[0] = lam_m[N - 1]
                for r in range(1, N):
                    alpha_m[r] = rhs_m[r] + lam_m[r - 1] * alpha_m[r - 1]
                    beta_m[r] = lam_m[r - 1] * beta_m[r - 1]
                y_last = alpha_m[N - 1] / denom_m
                for r in range(N):
                    h_m[r][j] = (alpha_m[r] + beta_m[r] * y_last) / u_m[r]
            k1_tot = k2_tot = k3_tot = k4_tot = mp.mpf(0)
            for r in range(N):
                m1 = -h_m[r][1]
                m2 = 2 * h_m[r][2]
                m3 = -6 * h_m[r][3]
                m4 = 24 * h_m[r][4]
                k1_tot += m1
                k2_tot += m2 - m1 ** 2
                k3_tot += m3 - 3 * m2 * m1 + 2 * m1 ** 3
                k4_tot += m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
            T2 = float(k2_tot / k1_tot ** 2)
            T3 = float(k3_tot / k1_tot ** 3)
            T4 = float(k4_tot / k1_tot ** 4)
            A = float(A_m)
            cth_m = mp.coth(A_m / 2)
            f2_m = cth_m
            f3_m = 3 * cth_m ** 2 - 1
            f4_m = 15 * cth_m ** 3 - 9 * cth_m
            T2_m = k2_tot / k1_tot ** 2
            T3_m = k3_tot / k1_tot ** 3
            T4_m = k4_tot / k1_tot ** 4
            u2_m = (f2_m - T2_m) / 2
            u3_m = (T3_m - f3_m + 6 * f2_m * u2_m) / 6
            u4_m = (f4_m - 12 * f3_m * u2_m + 12 * f2_m * (u2_m ** 2 + 2 * u3_m) - T4_m) / 24
            return {
                "A": A,
                "u2": float(u2_m),
                "u3": float(u3_m),
                "u4": float(u4_m),
                "cu3_minus_u4": float(cth_m * u3_m - u4_m),
                "T2": T2,
                "T3": T3,
                "T4": T4,
                "S_FPT": float(mp.sqrt(A_m) * T3_m / (T2_m ** mp.mpf("1.5"))),
                "K_FPT": float(A_m * T4_m / (T2_m ** 2)),
            }

    denom = -np.expm1(-A)

    def _solve_bidiag(rhs: np.ndarray) -> np.ndarray:
        alpha = np.empty(N, dtype=np.float64)
        beta = np.empty(N, dtype=np.float64)
        alpha[0] = rhs[0]
        beta[0] = lam[N - 1]
        for r in range(1, N):
            alpha[r] = rhs[r] + lam[r - 1] * alpha[r - 1]
            beta[r] = lam[r - 1] * beta[r - 1]
        y_last = alpha[N - 1] / denom
        return (alpha + beta * y_last) / u

    h = np.zeros((N, 5), dtype=np.float64)
    h[:, 0] = 1.0
    for j in range(1, 5):
        rhs = np.zeros(N, dtype=np.float64)
        for r in range(N):
            rm1 = (r - 1) % N
            conv = sum(h[rm1, l] * h[r, j - l] for l in range(1, j))
            rhs[r] = -h[r, j - 1] + v[r] * conv
        h[:, j] = _solve_bidiag(rhs)

    k1_tot = k2_tot = k3_tot = k4_tot = 0.0
    for r in range(N):
        m1 = -h[r, 1]
        m2 = 2.0 * h[r, 2]
        m3 = -6.0 * h[r, 3]
        m4 = 24.0 * h[r, 4]
        k1_tot += m1
        k2_tot += m2 - m1 ** 2
        k3_tot += m3 - 3.0 * m2 * m1 + 2.0 * m1 ** 3
        k4_tot += m4 - 4.0 * m3 * m1 - 3.0 * m2 ** 2 + 12.0 * m2 * m1 ** 2 - 6.0 * m1 ** 4

    T2 = k2_tot / (k1_tot ** 2)
    T3 = k3_tot / (k1_tot ** 3)
    T4 = k4_tot / (k1_tot ** 4)
    cth = 1.0 / np.tanh(A / 2.0)
    f2 = cth
    f3 = 3.0 * cth * cth - 1.0
    f4 = 15.0 * (cth ** 3) - 9.0 * cth
    u2 = 0.5 * (f2 - T2)
    u3 = (T3 - f3 + 6.0 * f2 * u2) / 6.0
    u4 = (f4 - 12.0 * f3 * u2 + 12.0 * f2 * (u2 * u2 + 2.0 * u3) - T4) / 24.0
    return {
        "A": A,
        "u2": float(u2),
        "u3": float(u3),
        "u4": float(u4),
        "cu3_minus_u4": float(cth * u3 - u4),
        "T2": float(T2),
        "T3": float(T3),
        "T4": float(T4),
        "S_FPT": float(np.sqrt(A) * T3 / (T2 ** 1.5)),
        "K_FPT": float(A * T4 / (T2 ** 2)),
    }


def run_self_tests() -> None:
    print("Running wb_zolotarev.py self-tests...")
    rng = np.random.default_rng(2026)

    # 1. Residuals up to m=20 and quartic radical verification for m=1..12
    for m in [1, 2, 3, 4, 5, 8, 12, 20]:
        A = 4.5
        curve = solve_zolotarev_lower_curve(m, A, [1.0, 1.05, 1.5, 5.0, 50.0, 1000.0])
        for pt in curve:
            assert pt["residual"] < 1e-12, f"Residual failed for m={m}, h={pt['h']}: {pt['residual']}"
        # Monotonicity of v(h)
        vs = [pt["T2"] for pt in curve]
        assert all(vs[i] < vs[i + 1] for i in range(len(vs) - 1)), f"v(h) not strictly increasing for m={m}: {vs}"

        # Asymptotic endpoints: h=1 -> uniform (m+1)-ring, h=1e6 -> uniform m-ring
        if m <= 12:
            pt1 = curve[0]
            assert abs(pt1["T2"] - v_uniform(m + 1, A)) < 1e-12
            assert abs(pt1["S_FPT"] - s_1stage(A / (m + 1))) < 1e-11
            assert abs(pt1["K_FPT"] - k_1stage(A / (m + 1))) < 1e-10

            pt_hi_curve = solve_zolotarev_lower_by_inv_rhom(m, A, n_pts=40, s_min=1e-8)
            vs_inv = [p["T2"] for p in pt_hi_curve]
            assert all(vs_inv[i] < vs_inv[i + 1] for i in range(len(vs_inv) - 1)), f"inv_rhom T2 not strictly increasing m={m}"
            pt_hi = pt_hi_curve[-1]
            assert pt_hi["residual"] < 1e-12, f"s_min residual failed m={m}: {pt_hi['residual']}"
            assert abs(pt_hi["T2"] - v_uniform(m, A)) < 1e-6
            assert abs(pt_hi["S_FPT"] - s_1stage(A / m)) < 1e-5
            assert abs(pt_hi["K_FPT"] - k_1stage(A / m)) < 1e-4

            # Verify quartic radical formula at h=5.0
            pt5 = curve[3]
            l1, l2, l3, l4 = find_four_band_edges(pt5["rhos"], pt5["alpha"], A)
            assert l1 < l2 < abs(pt5["rhos"][-1]) < l3 < l4, "Band edge ordering failed"
            T1_q, T2_q, T3_q, T4_q = quartic_radical_T1_to_T4(l1, l2, l3, l4, abs(pt5["rhos"][-1]), m)
            expected_T1 = pt5["alpha"] / float(np.sinh(A / 2.0))
            assert abs(T1_q - expected_T1) / expected_T1 < 1e-11, f"T1_q={T1_q} vs {expected_T1}"
            assert abs(T2_q - pt5["T2"]) < 1e-11, f"T2 mismatch {T2_q} vs {pt5['T2']}"
            assert abs(T3_q - pt5["T3"]) < 1e-10, f"T3 mismatch {T3_q} vs {pt5['T3']}"
            assert abs(T4_q - pt5["T4"]) < 1e-9, f"T4 mismatch {T4_q} vs {pt5['T4']}"

    # 2. Upper Zolotarev curve test for N=3,4,5,6
    for N in [3, 4, 5, 6]:
        ucurve = solve_zolotarev_upper_curve(N, 5.0, [1.0, 1.2, 3.0, 20.0, 200.0])
        for pt in ucurve:
            assert pt["residual"] < 1e-12, f"Upper residual failed N={N}: {pt['residual']}"

    # 3. Vandermonde KKT verification against random Markov rings (N=3,4,5,6)
    for N in [3, 4, 5, 6]:
        A = 5.0
        u_grid = np.concatenate([[1.0], 1.0 + np.geomspace(1e-6, 1e5, 40)])
        uc = solve_zolotarev_upper_curve(N, A, u_grid)
        vs_u = [p["T2"] for p in uc]
        for trial in range(40):
            # Mix near-uniform and extreme-skewed rates
            lp = rng.normal(0.0, 2.0, N)
            af = rng.dirichlet(np.ones(N)) * A
            lm = lp - af
            kp, km = np.exp(lp), np.exp(lm)
            rm = ring_moments_from_rates(kp, km)
            v = rm["T2"]
            # Find interval m such that v_{m+1} <= v <= v_m
            m_match = None
            for m in range(1, N):
                if v_uniform(m + 1, A) - 1e-12 <= v <= v_uniform(m, A) + 1e-12:
                    m_match = m
                    break
            assert m_match is not None, f"v={v} out of range for N={N}"

            # Solve Z_{m_match, h} matching v by bisection on log(h-1)
            v_lo = v_uniform(m_match + 1, A)
            v_hi = v_uniform(m_match, A)
            if v <= v_lo + 1e-11:
                z_pt = solve_zolotarev_lower(m_match, A, 1.0)
            elif v >= v_hi - 1e-8:
                z_pt = solve_zolotarev_lower(m_match, A, 1e6)
            else:
                # Bisection on log10(h - 1) in [-9, 7]
                lo_x, hi_x = -9.0, 7.0
                for _ in range(45):
                    mid_x = 0.5 * (lo_x + hi_x)
                    h_mid = 1.0 + 10.0 ** mid_x
                    pt_mid = solve_zolotarev_lower(m_match, A, h_mid)
                    if pt_mid["T2"] < v:
                        lo_x = mid_x
                    else:
                        hi_x = mid_x
                z_pt = solve_zolotarev_lower(m_match, A, 1.0 + 10.0 ** (0.5 * (lo_x + hi_x)))

            assert rm["u3"] >= z_pt["u3"] - 1e-9, (
                f"KKT u3 violation on N={N} trial={trial}: {rm['u3']} < {z_pt['u3']}"
            )
            assert rm["cu3_minus_u4"] >= z_pt["cu3_minus_u4"] - 1e-9, (
                f"KKT (cu3-u4) violation on N={N} trial={trial}: {rm['cu3_minus_u4']} < {z_pt['cu3_minus_u4']}"
            )
            assert rm["S_FPT"] >= z_pt["S_FPT"] - 1e-7
            assert rm["K_FPT"] >= z_pt["K_FPT"] - 1e-6

            # Check upper Zolotarev curve tilde{Z}_{N, h} matching v
            vN_lo = v_uniform(N, A)
            v1_hi = v_uniform(1, A)
            if v > vN_lo + 1e-9 and v < v1_hi - 1e-6:
                for idx in range(len(uc) - 1):
                    if vs_u[idx] <= v <= vs_u[idx + 1]:
                        # linear blend check or bisect
                        frac = (v - vs_u[idx]) / max(1e-15, vs_u[idx + 1] - vs_u[idx])
                        u3_up = uc[idx]["u3"] * (1 - frac) + uc[idx + 1]["u3"] * frac
                        assert rm["u3"] <= u3_up + 1e-5, f"Upper u3 exceeded: {rm['u3']} > {u3_up}"
                        break

    print("All wb_zolotarev.py self-tests PASSED!")


if __name__ == "__main__":
    run_self_tests()
