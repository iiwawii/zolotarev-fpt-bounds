"""Part III: Finite-Threshold Corrections, Zero-Bias Differential Cumulant Cancellation,
and Single-Molecule Experimental Inference Benchmarks.

Provides:
  1. Exact lifted-chain 1-step advance cumulants (kappa_1..kappa_4) and exact finite-S_th
     mixture cumulants for arbitrary initial distributions (including NESS).
  2. Analytical O(A / S_th) finite-threshold asymptotic expansion (Theorem III-1).
  3. Exact two-threshold differential cumulant cancellation (Theorem III-2).
  4. Vectorized batch Gillespie simulator for multi-threshold FPT crossing times.
  5. Biophysical case studies: F1-ATPase rotary motor (3-state + ADP-inhibited trap) and
     Kinesin-1 under opposing load (4-state 2-cycle futile-hydrolysis network).
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import wb_zolotarev as wz


def _ness_distribution(W: np.ndarray) -> np.ndarray:
    N = W.shape[0]
    M = W.copy()
    M[-1, :] = 1.0
    rhs = np.zeros(N, dtype=np.float64)
    rhs[-1] = 1.0
    pi = np.linalg.solve(M, rhs)
    pi = np.maximum(pi, 0.0)
    return pi / float(np.sum(pi))


def _ring_generator(kp: np.ndarray, km: np.ndarray) -> np.ndarray:
    N = len(kp)
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        j = (i + 1) % N
        W[j, i] += kp[i]
        W[i, i] -= kp[i]
        W[i, j] += km[i]
        W[j, j] -= km[i]
    return W


def exact_step_cumulants(kp: np.ndarray, km: np.ndarray) -> np.ndarray:
    """Exact cumulants (kappa_1..kappa_4) of each 1-step lifted-chain advance time eta_r (r -> r+1).

    Indexing convention: kp[i] is rate i -> i+1, km[i] is rate i+1 -> i.
    Therefore from site r: forward rate u[r] = kp[r], backward rate v[r] = km[(r-1)%N].
    Recurrence: (u_r + v_r + s) h_r(s) = u_r + v_r h_{r-1}(s) h_r(s).
    Uses a scale-invariant O(N) cyclic bidiagonal sweep in y_r = u_r h_{r,j} with mpmath fallback
    when local affinity barriers exceed float64 dynamic range.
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
        raise ValueError(f"Cycle affinity must be strictly positive, got A={A}")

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
            kaps = np.zeros((N, 4), dtype=np.float64)
            ts_m = mp.mpf(str(t_scale))
            for r in range(N):
                m1 = -h_m[r][1]
                m2 = 2 * h_m[r][2]
                m3 = -6 * h_m[r][3]
                m4 = 24 * h_m[r][4]
                k1 = m1
                k2 = m2 - m1 ** 2
                k3 = m3 - 3 * m2 * m1 + 2 * m1 ** 3
                k4 = m4 - 4 * m3 * m1 - 3 * m2 ** 2 + 12 * m2 * m1 ** 2 - 6 * m1 ** 4
                kaps[r] = [
                    float(k1 / ts_m),
                    float(k2 / ts_m ** 2),
                    float(k3 / ts_m ** 3),
                    float(k4 / ts_m ** 4),
                ]
            return kaps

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

    kaps = np.zeros((N, 4), dtype=np.float64)
    for r in range(N):
        m1 = -h[r, 1]
        m2 = 2.0 * h[r, 2]
        m3 = -6.0 * h[r, 3]
        m4 = 24.0 * h[r, 4]
        k1 = m1
        k2 = m2 - m1 ** 2
        k3 = m3 - 3.0 * m2 * m1 + 2.0 * m1 ** 3
        k4 = m4 - 4.0 * m3 * m1 - 3.0 * m2 ** 2 + 12.0 * m2 * m1 ** 2 - 6.0 * m1 ** 4
        kaps[r] = [k1, k2, k3, k4]
    for j in range(4):
        kaps[:, j] /= t_scale ** (j + 1)
    return kaps


def _cycle_potential(kp: np.ndarray, km: np.ndarray) -> np.ndarray:
    N = len(kp)
    phi = np.zeros(N, dtype=np.float64)
    for r in range(1, N):
        phi[r] = phi[r - 1] + float(np.log(kp[r - 1] / km[r - 1]))
    return phi


def _mix_cumulants(cond_kaps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact Law-of-Total-Cumulants mixture via mean-centered moments (avoids large-mean cancellation)."""
    mu = float(np.dot(weights, cond_kaps[:, 0]))
    d = cond_kaps[:, 0] - mu
    k2 = cond_kaps[:, 1]
    k3 = cond_kaps[:, 2]
    k4 = cond_kaps[:, 3]
    M2 = float(np.dot(weights, k2 + d * d))
    M3 = float(np.dot(weights, k3 + 3.0 * k2 * d + d ** 3))
    M4 = float(np.dot(weights, k4 + 3.0 * k2 * k2 + 4.0 * k3 * d + 6.0 * k2 * d * d + d ** 4))
    return np.array([mu, M2, M3, M4 - 3.0 * M2 * M2], dtype=np.float64)


def exact_finite_Sth_SK(
    kp: np.ndarray,
    km: np.ndarray,
    S_th: float,
    pi_init: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Exact finite-threshold population cumulants (K1..K4) and scaled (S, K) for medium-entropy FPT.

    Requires A > 0 and S_th > S_back := max_{i: pi_init[i]>0} max_{m < i} Delta S(i -> m)
    so that backward crossing is impossible on the universal cover Z.
    """
    kp = np.asarray(kp, dtype=np.float64)
    km = np.asarray(km, dtype=np.float64)
    N = len(kp)
    A = float(np.sum(np.log(kp / km)))
    if A <= 0.0:
        raise ValueError(f"Cycle affinity must be strictly positive, got A={A}")
    if pi_init is None:
        pi_init = _ness_distribution(_ring_generator(kp, km))
    else:
        pi_init = np.asarray(pi_init, dtype=np.float64)
        pi_init = pi_init / float(np.sum(pi_init))

    phi = _cycle_potential(kp, km)
    # Exact backward-crossing barrier (including m = i so S_back >= 0 automatically)
    S_back = 0.0
    for i in range(N):
        if pi_init[i] > 0.0:
            vals_b = [phi[r] - phi[i] for r in range(i)] + [phi[r] - phi[i] - A for r in range(i, N)]
            S_back = max(S_back, float(max(vals_b)))
    if S_th <= S_back + 1e-12:
        raise ValueError(
            f"Threshold S_th={S_th:.6g} violates no-backward-crossing condition S_th > S_back={S_back:.6g}"
        )

    step_kaps = exact_step_cumulants(kp, km)
    cyc_kaps = np.sum(step_kaps, axis=0)

    m_hits = []
    n_fulls = []
    rems = []
    max_abs_phi = float(np.max(np.abs(phi)))
    eps64 = float(np.finfo(np.float64).eps)
    for i in range(N):
        q_start = max(0, int(np.floor((S_th + phi[i] - float(np.max(phi))) / A)) - 2)
        q_end = int(np.ceil((S_th + phi[i] - float(np.min(phi))) / A)) + 3
        m_hit = None
        for m in range(max(i + 1, q_start * N), q_end * N + N):
            q, r = divmod(m, N)
            tol = max(1e-13, 8.0 * eps64 * (abs(S_th) + abs(A) * max(1, abs(q)) * N + max_abs_phi))
            if (phi[r] - phi[i]) - (S_th - A * q) >= -tol:
                m_hit = m
                break
        if m_hit is None:
            raise RuntimeError(f"Failed to locate hitting lift site for S_th={S_th}, state={i}")
        m_hits.append(m_hit)
        n_full, rem = divmod(m_hit - i, N)
        n_fulls.append(n_full)
        rems.append(rem)

    # Extract common full cycles before mixing so large S_th never suffers 4th-moment cancellation.
    n_common = min(n_fulls[i] for i in range(N) if pi_init[i] > 0.0)
    rem_kaps = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        kv = (n_fulls[i] - n_common) * cyc_kaps.copy()
        for t_idx in range(rems[i]):
            kv += step_kaps[(i + t_idx) % N]
        rem_kaps[i] = kv

    K_vec = n_common * cyc_kaps + _mix_cumulants(rem_kaps, pi_init)
    S_fin = float(np.sqrt(S_th) * K_vec[2] / (K_vec[1] ** 1.5))
    K_fin = float(S_th * K_vec[3] / (K_vec[1] ** 2))
    S_inf = float(np.sqrt(A) * cyc_kaps[2] / (cyc_kaps[1] ** 1.5))
    K_inf = float(A * cyc_kaps[3] / (cyc_kaps[1] ** 2))
    return {
        "S_th": float(S_th),
        "S_back": float(S_back),
        "A": A,
        "kaps": K_vec,
        "cyc_kaps": cyc_kaps,
        "S_fin": S_fin,
        "K_fin": K_fin,
        "S_inf": S_inf,
        "K_inf": K_inf,
        "m_hits": m_hits,
    }


def asymptotic_O1_finite_Sth(
    kp: np.ndarray,
    km: np.ndarray,
    S_th: float,
    pi_init: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact O(A / S_th) asymptotic expansion (Theorem III-1) matching exact_finite_Sth_SK."""
    kp = np.asarray(kp, dtype=np.float64)
    km = np.asarray(km, dtype=np.float64)
    N = len(kp)
    A = float(np.sum(np.log(kp / km)))
    if pi_init is None:
        pi_init = _ness_distribution(_ring_generator(kp, km))
    else:
        pi_init = np.asarray(pi_init, dtype=np.float64)
        pi_init = pi_init / float(np.sum(pi_init))

    phi = _cycle_potential(kp, km)
    step_kaps = exact_step_cumulants(kp, km)
    cyc_kaps = np.sum(step_kaps, axis=0)
    k1, k2, k3, k4 = cyc_kaps

    # Compute exact periodic boundary offset delta_j = K_j(S_th) - (S_th/A) * k_j (O(1) bounded periodic function of S_th mod A)
    exact = exact_finite_Sth_SK(kp, km, S_th, pi_init)
    delta = exact["kaps"] - (S_th / A) * cyc_kaps
    d2, d3, d4 = float(delta[1]), float(delta[2]), float(delta[3])

    S_inf = float(np.sqrt(A) * k3 / (k2 ** 1.5))
    K_inf = float(A * k4 / (k2 ** 2))
    S_O1 = S_inf * (1.0 + (A / S_th) * (d3 / k3 - 1.5 * d2 / k2))
    K_O1 = K_inf * (1.0 + (A / S_th) * (d4 / k4 - 2.0 * d2 / k2))
    return {
        "S_O1": float(S_O1),
        "K_O1": float(K_O1),
        "delta_2": d2,
        "delta_3": d3,
        "delta_4": d4,
        "S_err_O1": float(exact["S_fin"] - S_O1),
        "K_err_O1": float(exact["K_fin"] - K_O1),
    }


def simulate_fpt_batch(
    W: np.ndarray,
    edge_rewards: np.ndarray,
    thresholds: Sequence[float],
    n_traj: int = 20000,
    seed: int = 2026,
    pi_init: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast vectorized batch Gillespie simulator returning exact crossing times.

    Parameters
    ----------
    W : (N, N) ndarray with W[j, i] = rate i -> j (i != j) and negative diagonal.
    edge_rewards : (N, N) ndarray with reward[j, i] earned on jump i -> j.
    thresholds : ascending list of positive thresholds [S_1, S_2, ...].
    Returns
    -------
    t_cross : (n_traj, len(thresholds)) ndarray of exact first-passage times.
    """
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    thr = np.asarray(thresholds, dtype=np.float64)
    n_thr = len(thr)
    if pi_init is None:
        pi_init = _ness_distribution(W)
    else:
        pi_init = np.asarray(pi_init, dtype=np.float64)
        pi_init = pi_init / float(np.sum(pi_init))

    exit_rates = -np.diag(W)
    # Build CDF of jump destinations for each state i
    jump_cdf = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        probs = W[:, i].copy()
        probs[i] = 0.0
        probs = np.maximum(probs, 0.0)
        probs /= float(np.sum(probs))
        jump_cdf[i] = np.cumsum(probs)
        jump_cdf[i, -1] = 1.0

    # Initialize active trajectories
    states = rng.choice(N, size=n_traj, p=pi_init)
    times = np.zeros(n_traj, dtype=np.float64)
    scores = np.zeros(n_traj, dtype=np.float64)
    next_k = np.zeros(n_traj, dtype=np.int32)
    t_cross = np.empty((n_traj, n_thr), dtype=np.float64)

    active_idx = np.arange(n_traj, dtype=np.int32)
    while len(active_idx) > 0:
        m = len(active_idx)
        st = states[active_idx]
        rates = exit_rates[st]
        dt = rng.exponential(1.0 / rates)
        times[active_idx] += dt

        u = rng.random(m)
        # Vectorized destination lookup
        cdfs = jump_cdf[st]
        new_st = np.sum(u[:, None] > cdfs, axis=1).astype(np.int32)
        new_st = np.minimum(new_st, N - 1)

        rew = edge_rewards[new_st, st]
        scores[active_idx] += rew
        states[active_idx] = new_st

        # Check threshold crossings (a single jump can cross >= 1 threshold)
        sc = scores[active_idx]
        nk = next_k[active_idx]
        crossed = sc >= thr[nk]
        if np.any(crossed):
            c_local = np.nonzero(crossed)[0]
            for idx_loc in c_local:
                gi = active_idx[idx_loc]
                s_val = scores[gi]
                t_val = times[gi]
                k_cur = next_k[gi]
                while k_cur < n_thr and s_val >= thr[k_cur]:
                    t_cross[gi, k_cur] = t_val
                    k_cur += 1
                next_k[gi] = k_cur
            still = next_k[active_idx] < n_thr
            active_idx = active_idx[still]

    return t_cross


def _sample_k_stats(x: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute unbiased Fisher sample k-statistics (k1, k2, k3, k4) without dividing by variance."""
    n = len(x)
    mu = float(np.mean(x))
    dx = x - mu
    m2 = float(np.mean(dx ** 2))
    m3 = float(np.mean(dx ** 3))
    m4 = float(np.mean(dx ** 4))
    k1 = mu
    k2 = (n / (n - 1.0)) * m2
    k3 = (n ** 2 / ((n - 1.0) * (n - 2.0))) * m3
    k4 = (n ** 2 / ((n - 1.0) * (n - 2.0) * (n - 3.0))) * ((n + 1.0) * m4 - 3.0 * (n - 1.0) * m2 * m2)
    return k1, k2, k3, k4


def estimate_cumulants_and_sk(samples: np.ndarray, scale: float) -> Dict[str, float]:
    """Unbiased sample Fisher k-statistics k1..k4 and scaled (S, K)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("samples must be a 1D array.")
    if len(x) < 4:
        raise ValueError(f"At least 4 samples are required, got n={len(x)}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("samples must contain only finite values.")
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"scale must be finite and strictly positive, got scale={scale}.")
    k1, k2, k3, k4 = _sample_k_stats(x)
    if k2 <= 0.0:
        raise ValueError("Sample variance k2 must be strictly positive.")
    S = float(np.sqrt(scale) * k3 / (k2 ** 1.5))
    K = float(scale * k4 / (k2 ** 2))
    return {"k1": k1, "k2": k2, "k3": k3, "k4": k4, "S": S, "K": K}


def bootstrap_diff_sk(
    t1: np.ndarray,
    t2: np.ndarray,
    dS: float,
    n_boot: int = 400,
    seed: int = 123,
) -> Dict[str, object]:
    """Point estimate and conditional bootstrap 95% CI for differential (S_diff, K_diff).

    Resamples with zero or negative (differential) variance are excluded from the bootstrap
    distribution; ``n_valid`` and ``valid_rate`` report the retained fraction.
    """
    x1 = np.asarray(t1, dtype=np.float64)
    x2 = np.asarray(t2, dtype=np.float64)
    if x1.ndim != 1 or x2.ndim != 1 or x1.shape != x2.shape:
        raise ValueError("t1 and t2 must be 1D arrays of equal length.")
    n = len(x1)
    if n < 4:
        raise ValueError(f"At least 4 paired samples are required, got n={n}.")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(x2))):
        raise ValueError("t1 and t2 must contain only finite values.")
    if dS <= 0.0 or not np.isfinite(dS):
        raise ValueError(f"Threshold spacing dS must be finite and strictly positive, got dS={dS}.")
    _, k2_1, k3_1, k4_1 = _sample_k_stats(x1)
    _, k2_2, k3_2, k4_2 = _sample_k_stats(x2)
    if k2_1 <= 0.0 or k2_2 <= 0.0:
        raise ValueError("Sample variances of t1 and t2 must be strictly positive.")
    dk2 = k2_2 - k2_1
    if dk2 <= 0.0:
        raise ValueError(f"Differential sample variance dk2 must be strictly positive, got dk2={dk2}.")
    dk3 = k3_2 - k3_1
    dk4 = k4_2 - k4_1
    S_diff = float(np.sqrt(dS) * dk3 / (dk2 ** 1.5))
    K_diff = float(dS * dk4 / (dk2 ** 2))

    rng = np.random.default_rng(seed)
    S_b = np.empty(n_boot, dtype=np.float64)
    K_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, b_k2_1, b_k3_1, b_k4_1 = _sample_k_stats(x1[idx])
        _, b_k2_2, b_k3_2, b_k4_2 = _sample_k_stats(x2[idx])
        d2 = b_k2_2 - b_k2_1
        d3 = b_k3_2 - b_k3_1
        d4 = b_k4_2 - b_k4_1
        if d2 > 0.0 and b_k2_1 > 0.0 and b_k2_2 > 0.0:
            S_b[b] = np.sqrt(dS) * d3 / (d2 ** 1.5)
            K_b[b] = dS * d4 / (d2 ** 2)
        else:
            S_b[b] = np.nan
            K_b[b] = np.nan
    S_b = S_b[np.isfinite(S_b)]
    K_b = K_b[np.isfinite(K_b)]
    if len(S_b) < 2 or len(K_b) < 2:
        raise ValueError(f"Too few valid bootstrap resamples ({len(S_b)}/{n_boot}) with positive differential variance.")
    return {
        "S_diff": S_diff,
        "S_se": float(np.std(S_b, ddof=1)),
        "S_ci95": [float(np.percentile(S_b, 2.5)), float(np.percentile(S_b, 97.5))],
        "K_diff": K_diff,
        "K_se": float(np.std(K_b, ddof=1)),
        "K_ci95": [float(np.percentile(K_b, 2.5)), float(np.percentile(K_b, 97.5))],
        "dk2": float(dk2),
        "dk3": float(dk3),
        "dk4": float(dk4),
        "n_valid": int(len(S_b)),
        "valid_rate": float(len(S_b) / n_boot),
    }


def edge_entropy_rewards(W: np.ndarray) -> np.ndarray:
    """Medium-entropy reward matrix log(W[j,i]/W[i,j])."""
    N = W.shape[0]
    R = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j and W[j, i] > 0.0 and W[i, j] > 0.0:
                R[j, i] = float(np.log(W[j, i] / W[i, j]))
    return R


def _validate_entropy_grid(W: np.ndarray, grid_step: float, tol: float = 1e-11) -> None:
    """Validate that grid_step > 0 and every nonzero off-diagonal transition is bidirectional
    with entropy increment an integer multiple of grid_step.
    """
    if grid_step <= 0.0 or not np.isfinite(grid_step):
        raise ValueError(f"grid_step must be finite and strictly positive, got {grid_step}.")
    N = W.shape[0]
    for i in range(N):
        for j in range(N):
            if i == j or W[j, i] == 0.0:
                continue
            if W[i, j] <= 0.0 or W[j, i] < 0.0:
                raise ValueError(f"Transition ({i}->{j}) must be bidirectional with strictly positive rates.")
            raw = math.log(float(W[j, i]) / float(W[i, j])) / float(grid_step)
            if abs(raw - round(raw)) > tol:
                raise ValueError(
                    f"Edge ({i}->{j}) entropy increment {math.log(float(W[j, i]) / float(W[i, j])):.6g} "
                    f"is not an integer multiple of grid_step={grid_step}."
                )


def exact_lifted_paired_sk(
    W: np.ndarray,
    S1: float,
    S2: float,
    grid_step: float = 2.0,
    lower_cutoff: int = 64,
    n_ref: int = 20000,
) -> Dict[str, float]:
    """Exact lifted-chain joint moments (up to order 8) and paired delta-method SEs for (T(S1), T(S2)).

    Assumes every nonzero edge entropy increment ln(W[j, i] / W[i, j]) is an integer multiple of
    grid_step, and uses absorbing boundary at -lower_cutoff * grid_step.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    _validate_entropy_grid(W, grid_step)
    if S1 <= 0.0 or not np.isfinite(S1) or not np.isfinite(S2):
        raise ValueError(f"Thresholds must be finite with S1 > 0, got S1={S1}, S2={S2}.")
    N = W.shape[0]
    pi = _ness_distribution(W)
    h1 = int(np.ceil(S1 / grid_step - 1e-12))
    h2 = int(np.ceil(S2 / grid_step - 1e-12))
    if h2 <= h1:
        raise ValueError(
            f"Thresholds S1={S1}, S2={S2} map to the same or inverted discrete grid level "
            f"(h1={h1}, h2={h2} for grid_step={grid_step}); choose S2 sufficiently larger than S1."
        )
    dS = float(S2 - S1)

    def build_solver(h: int):
        n = N * (h + lower_cutoff)
        Q = sp.lil_matrix((n, n), dtype=np.float64)
        for k in range(-lower_cutoff, h):
            for j in range(N):
                for i in range(N):
                    if W[j, i] == 0.0:
                        continue
                    d = 0 if i == j else int(round(np.log(W[j, i] / W[i, j]) / grid_step))
                    if -lower_cutoff <= k + d < h:
                        Q[(k + lower_cutoff) * N + i, (k + lower_cutoff + d) * N + j] = -W[j, i]
        return spla.splu(Q.tocsc()).solve, n

    s1, n1 = build_solver(h1)
    s2, n2 = build_solver(h2)
    u: Dict[Tuple[int, int], np.ndarray] = {(0, 0): np.ones(n2, dtype=np.float64)}
    for q in range(1, 9):
        u[(0, q)] = s2(q * u[(0, q - 1)])
    for p in range(1, 9):
        for q in range(9 - p):
            rhs = p * u[(p - 1, q)][:n1] + (q * u[(p, q - 1)] if q else 0.0)
            u[(p, q)] = s1(rhs)
    M = np.zeros((9, 9), dtype=np.float64)
    for (p, q), vec in u.items():
        M[p, q] = float(pi @ vec[N * lower_cutoff : N * lower_cutoff + N])

    def polys(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.polynomial.Polynomial([-m[1], 1.0])
        ev = lambda poly: float(poly.coef @ m[: len(poly.coef)])
        v = ev(x ** 2)
        t = ev(x ** 3)
        k = ev(x ** 4) - 3.0 * v * v
        P_mat = np.array([
            np.pad(z.coef, (0, 5 - len(z.coef)))
            for z in [
                x * x - v,
                x ** 3 - t - 3.0 * v * x,
                x ** 4 - 4.0 * t * x - 6.0 * v * x * x + 3.0 * v * v - k,
            ]
        ])
        return np.array([v, t, k], dtype=np.float64), P_mat

    a_k, P = polys(M[:, 0])
    b_k, R = polys(M[0, :])
    dv, dt, dk = b_k - a_k
    if dv <= 0.0:
        raise ValueError(f"Non-positive differential variance dv={dv} for S1={S1}, S2={S2}.")
    S_pop = float((dS ** 0.5) * dt / (dv ** 1.5))
    K_pop = float(dS * dk / (dv ** 2))

    # Delta-method asymptotic SE at n_ref
    ses = []
    for grad_d, scale in [
        (np.array([-1.5 * dt / dv, 1.0, 0.0]), (dS ** 0.5) / (dv ** 1.5)),
        (np.array([-2.0 * dk / dv, 0.0, 1.0]), dS / (dv ** 2)),
    ]:
        p_v = grad_d @ P
        q_v = grad_d @ R
        var = float(
            np.convolve(p_v, p_v) @ M[:, 0]
            + np.convolve(q_v, q_v) @ M[0, :]
            - 2.0 * (p_v @ M[:5, :5] @ q_v)
        )
        ses.append(float(np.sqrt(max(var, 0.0) / n_ref) * scale))

    S_floor, K_floor = 3.90972893, 25.09133748
    n95_S = float(n_ref * (3.289707 * ses[0] / (S_floor - S_pop)) ** 2) if S_pop < S_floor else float("inf")
    n95_K = float(n_ref * (3.289707 * ses[1] / (K_floor - K_pop)) ** 2) if K_pop < K_floor else float("inf")
    return {
        "S1": float(S1),
        "S2": float(S2),
        "delta_S": dS,
        "S_pop": S_pop,
        "K_pop": K_pop,
        "dk1": float(M[0, 1] - M[1, 0]),
        "dk2": float(dv),
        "dk3": float(dt),
        "dk4": float(dk),
        "se_S_20k": ses[0],
        "se_K_20k": ses[1],
        "wald_N95_S": n95_S,
        "wald_N95_K": n95_K,
    }


def kinesin_long_threshold_renewal(
    W: np.ndarray,
    S1_list: Sequence[float] = (36.0, 144.0, 288.0, 576.0, 1152.0, 2304.0),
    dS: float = 36.0,
    lower_cutoff: int = 64,
    grid_step: float = 2.0,
) -> List[Dict[str, float]]:
    """High-precision numerical forward-level renewal recursion for Kinesin-1 differential cumulants.

    Uses a sparse LU factorization of the single-upward-step exit problem on the truncated negative
    ladder [-lower_cutoff, 0] (in units of grid_step; convergence verified across {32, 64, 96})
    followed by a mean-shifted 4th-order matrix renewal recursion for U(m) = T(m) - m * tau_unit.
    First-passage thresholds are mapped to discrete levels via upward ceiling.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from extensions.multicyclic_breaking import general_network_FPT_SK

    _validate_entropy_grid(W, grid_step)
    if dS <= 0.0 or not np.isfinite(dS) or any(float(s) <= 0.0 or not np.isfinite(s) for s in S1_list):
        raise ValueError(f"Thresholds must be finite and strictly positive with dS > 0, got dS={dS}.")
    rew = edge_entropy_rewards(W)
    n = W.shape[0]
    L_neg = int(lower_cutoff)
    n_tr = L_neg + 1
    N_sys = n * n_tr
    max_step = max(
        int(round(rew[j, i] / grid_step))
        for i in range(n)
        for j in range(n)
        if i != j and W[j, i] > 0.0
    )

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    B_exit = {k: np.zeros((N_sys, n), dtype=np.float64) for k in range(1, max_step + 1)}
    for lvl in range(-L_neg, 1):
        row_base = (lvl + L_neg) * n
        for i in range(n):
            rows.append(row_base + i)
            cols.append(row_base + i)
            vals.append(float(-W[i, i]))
            for j in range(n):
                if i == j or W[j, i] == 0.0:
                    continue
                step = int(round(rew[j, i] / grid_step))
                nlvl = lvl + step
                if nlvl <= -L_neg:
                    nlvl = -L_neg
                if nlvl <= 0:
                    col_base = (nlvl + L_neg) * n
                    rows.append(row_base + i)
                    cols.append(col_base + j)
                    vals.append(float(-W[j, i]))
                else:
                    B_exit[nlvl][row_base + i, j] += float(W[j, i])

    A_mat = sp.csc_matrix((vals, (rows, cols)), shape=(N_sys, N_sys))
    lu = spla.splu(A_mat)
    row0 = L_neg * n

    th = general_network_FPT_SK(W)
    tau_unit = float(grid_step) / float(th["c1"])

    # Raw exit moment matrices P_raw[a][k], then mean-shift to (T_up - k * tau_unit)^a
    binom = [[math.comb(r, a) for a in range(r + 1)] for r in range(5)]
    P_shift: List[List[np.ndarray]] = [[np.zeros((n, n)) for _ in range(max_step + 1)] for _ in range(5)]
    for k in range(1, max_step + 1):
        raw_k: List[np.ndarray] = []
        X = lu.solve(B_exit[k])
        raw_k.append(X[row0 : row0 + n, :].copy())
        for a in range(1, 5):
            X = lu.solve(a * X)
            raw_k.append(X[row0 : row0 + n, :].copy())
        for a in range(5):
            acc = np.zeros((n, n), dtype=np.float64)
            for j in range(a + 1):
                acc += binom[a][j] * ((-k * tau_unit) ** (a - j)) * raw_k[j]
            P_shift[a][k] = acc

    evals, evecs = np.linalg.eig(W)
    pi = np.real(evecs[:, np.argmin(np.abs(evals))])
    pi = pi / np.sum(pi)

    m_max = max(int(math.ceil((float(S1) + float(dS)) / grid_step - 1e-12)) for S1 in S1_list)
    M_arr = np.zeros((5, m_max + 1, n), dtype=np.float64)
    M_arr[0, :, :] = 1.0
    ones = np.ones(n, dtype=np.float64)
    for m in range(1, m_max + 1):
        for r in range(1, 5):
            acc_v = np.zeros(n, dtype=np.float64)
            for a in range(r + 1):
                c = binom[r][a]
                Pa = P_shift[a]
                for k in range(1, max_step + 1):
                    if m - k > 0:
                        acc_v += c * (Pa[k] @ M_arr[r - a, m - k])
                    else:
                        rem = (k - m) * tau_unit
                        acc_v += c * (rem ** (r - a)) * (Pa[k] @ ones)
            M_arr[r, m] = acc_v

    def _cum4(m_idx: int) -> Tuple[float, float, float, float]:
        m1v = float(pi @ M_arr[1, m_idx])
        m2v = float(pi @ M_arr[2, m_idx])
        m3v = float(pi @ M_arr[3, m_idx])
        m4v = float(pi @ M_arr[4, m_idx])
        k1 = m1v
        k2 = m2v - k1 * k1
        k3 = m3v - 3.0 * m2v * k1 + 2.0 * (k1 ** 3)
        k4 = m4v - 4.0 * m3v * k1 - 3.0 * (m2v * m2v) + 12.0 * m2v * (k1 * k1) - 6.0 * (k1 ** 4)
        return k1, k2, k3, k4

    out: List[Dict[str, float]] = []
    dS_f = float(dS)
    for S1 in S1_list:
        m1 = int(math.ceil(float(S1) / grid_step - 1e-12))
        m2 = int(math.ceil((float(S1) + float(dS)) / grid_step - 1e-12))
        if m2 <= m1:
            raise ValueError(
                f"Thresholds S1={S1}, S2={float(S1) + float(dS)} map to the same or inverted discrete grid level "
                f"(m1={m1}, m2={m2} for grid_step={grid_step}); choose dS sufficiently large."
            )
        c1 = _cum4(m1)
        c2 = _cum4(m2)
        dk2 = c2[1] - c1[1]
        if dk2 <= 0.0:
            raise ValueError(f"Non-positive differential variance dk2={dk2} for S1={S1}, S2={float(S1) + float(dS)}.")
        dk3 = c2[2] - c1[2]
        dk4 = c2[3] - c1[3]
        S_pop = float((dS_f ** 0.5) * dk3 / (dk2 ** 1.5))
        K_pop = float(dS_f * dk4 / (dk2 ** 2))
        out.append({
            "S1": float(S1),
            "S2": float(S1 + dS),
            "S_pop": S_pop,
            "K_pop": K_pop,
            "bias_S": S_pop - float(th["S_FPT"]),
            "bias_K": K_pop - float(th["K_FPT"]),
        })
    return out


def run_biophysical_case_studies(n_traj: int = 20000, seed: int = 2026) -> Dict[str, object]:
    """Run synthetic model benchmarks: F1-ATPase (single-edge mechanical step counting) and
    Kinesin-1 (4-state 2-cycle microscopic medium entropy, compared against exact lifted-chain
    population moments).
    """
    from extensions.multicyclic_breaking import general_network_FPT_SK

    results: Dict[str, object] = {}

    # -------------------------------------------------------------------------
    # Case 1: F1-ATPase synthetic model (single-edge mechanical step, Delta mu_ATP = 14 k_B T)
    # -------------------------------------------------------------------------
    A_f1 = 14.0
    # 1a. Uniform 3-state catalytic cycle
    kp_u = np.full(3, np.exp(A_f1 / 6.0))
    km_u = np.full(3, np.exp(-A_f1 / 6.0))
    W_u = _ring_generator(kp_u, km_u)
    rew_u = np.zeros((3, 3)); rew_u[0, 2] = A_f1; rew_u[2, 0] = -A_f1  # marked mechanical step 120 deg
    t_u = simulate_fpt_batch(W_u, rew_u, [2 * A_f1, 6 * A_f1], n_traj=n_traj, seed=seed)
    th_u = general_network_FPT_SK(W_u)
    est_u_raw = estimate_cumulants_and_sk(t_u[:, 0], 2 * A_f1)
    est_u_diff = bootstrap_diff_sk(t_u[:, 0], t_u[:, 1], 4 * A_f1, n_boot=300, seed=seed + 1)

    # 1b. Low-[ATP] unicyclic rate-limiting bottleneck (approaches Z_tilde_{3, h*})
    kp_b = np.array([1.0, 25.0, 25.0])
    km_b = np.array([1.0 * np.exp(-A_f1) * 25.0 * 25.0 / (2.0 * 2.0), 2.0, 2.0])
    assert abs(float(np.sum(np.log(kp_b / km_b))) - A_f1) < 1e-12
    W_b = _ring_generator(kp_b, km_b)
    rew_b = np.zeros((3, 3)); rew_b[0, 2] = A_f1; rew_b[2, 0] = -A_f1
    t_b = simulate_fpt_batch(W_b, rew_b, [2 * A_f1, 6 * A_f1], n_traj=n_traj, seed=seed + 10)
    th_b = general_network_FPT_SK(W_b)
    est_b_raw = estimate_cumulants_and_sk(t_b[:, 0], 2 * A_f1)
    est_b_diff = bootstrap_diff_sk(t_b[:, 0], t_b[:, 1], 4 * A_f1, n_boot=300, seed=seed + 11)

    # 1c. Off-pathway ADP-inhibited pause/trap state attached to state 0 (branched, Betti number 1)
    W_t = np.zeros((4, 4), dtype=np.float64)
    W_t[:3, :3] = W_u
    k_in_adp = 0.08 * float(np.exp(A_f1 / 6.0))
    k_out_adp = 0.04 * float(np.exp(A_f1 / 6.0))
    W_t[3, 0] = k_in_adp
    W_t[0, 3] = k_out_adp
    for i in range(4):
        W_t[i, i] = -float(np.sum(W_t[:, i]) - W_t[i, i])
    rew_t = np.zeros((4, 4)); rew_t[0, 2] = A_f1; rew_t[2, 0] = -A_f1
    t_t = simulate_fpt_batch(W_t, rew_t, [2 * A_f1, 6 * A_f1], n_traj=n_traj, seed=seed + 20)
    th_t = general_network_FPT_SK(W_t)
    est_t_raw = estimate_cumulants_and_sk(t_t[:, 0], 2 * A_f1)
    est_t_diff = bootstrap_diff_sk(t_t[:, 0], t_t[:, 1], 4 * A_f1, n_boot=300, seed=seed + 21)

    results["f1_atpase"] = {
        "observable": "single_edge_mechanical_step",
        "is_synthetic": True,
        "A": A_f1,
        "n_traj": n_traj,
        "uniform": {"theory": th_u, "raw_n2": est_u_raw, "diff_n2_n6": est_u_diff},
        "low_atp_bottleneck": {"theory": th_b, "raw_n2": est_b_raw, "diff_n2_n6": est_b_diff},
        "adp_inhibited_trap": {"theory": th_t, "raw_n2": est_t_raw, "diff_n2_n6": est_t_diff},
    }

    # -------------------------------------------------------------------------
    # Case 2: Kinesin-1 synthetic 4-state 2-cycle model (microscopic medium entropy)
    # Tight-coupled forward step: A1 = 4 k_B T; futile hydrolysis cycle: A2 = 18 k_B T
    # -------------------------------------------------------------------------
    A1_kin = 4.0
    A2_kin = 18.0
    W_kin = np.zeros((4, 4), dtype=np.float64)
    M_kin = 20.0
    # Fast symmetric return edge 2 <-> 0 (affinity 0, rate M_kin = 20.0)
    W_kin[0, 2] = M_kin; W_kin[2, 0] = M_kin
    # Branch 1 (tight-coupled forward steps, affinity A1 = 4): 0 <-> 1 symmetric M_kin = 20.0; 1 <-> 2 biased
    W_kin[1, 0] = M_kin; W_kin[0, 1] = M_kin
    r_kin1 = 1.0 / (A1_kin * float(np.sinh(0.5 * A1_kin)))
    W_kin[2, 1] = r_kin1 * float(np.exp(0.5 * A1_kin))
    W_kin[1, 2] = r_kin1 * float(np.exp(-0.5 * A1_kin))
    # Branch 2 (rare futile hydrolysis cycle, affinity A2 = 18): 0 <-> 3 symmetric M_kin = 20.0; 3 <-> 2 biased
    W_kin[3, 0] = M_kin; W_kin[0, 3] = M_kin
    eps_kin = 0.015
    W_kin[2, 3] = eps_kin
    W_kin[3, 2] = eps_kin * float(np.exp(-A2_kin))
    for i in range(4):
        W_kin[i, i] = -float(np.sum(W_kin[:, i]) - W_kin[i, i])

    rew_kin = edge_entropy_rewards(W_kin)
    th_kin = general_network_FPT_SK(W_kin)

    # Exact lifted-chain population moments at legacy (25, 65) and LCM-spaced (36, 72)
    pop_25_65 = exact_lifted_paired_sk(W_kin, 25.0, 65.0, grid_step=2.0, lower_cutoff=64, n_ref=n_traj)
    # Note: edge entropy jumps are all even integers (0, +-4, +-18), so crossing >=25 is identical to >=26,
    # and crossing >=65 is identical to >=66!
    pop_36_72 = exact_lifted_paired_sk(W_kin, 36.0, 72.0, grid_step=2.0, lower_cutoff=64, n_ref=n_traj)

    # Residual multicyclic finite-threshold bias ladder (delta_S = 36 = lcm(4, 18))
    ladder = []
    for S1_v in [24.0, 36.0, 54.0, 72.0, 108.0, 144.0]:
        pv = exact_lifted_paired_sk(W_kin, S1_v, S1_v + 36.0, grid_step=2.0, lower_cutoff=64, n_ref=n_traj)
        ladder.append({
            "S1": S1_v,
            "S2": S1_v + 36.0,
            "S_pop": pv["S_pop"],
            "K_pop": pv["K_pop"],
            "bias_S": pv["S_pop"] - th_kin["S_FPT"],
            "bias_K": pv["K_pop"] - th_kin["K_FPT"],
            "wald_N95_S": pv["wald_N95_S"],
            "wald_N95_K": pv["wald_N95_K"],
        })

    # Long-threshold renewal recursion confirming eventual decay of multicyclic residual bias
    long_decay = kinesin_long_threshold_renewal(
        W_kin, S1_list=(36, 144, 288, 576, 1152, 2304), dS=36, lower_cutoff=64, grid_step=2.0
    )

    # Vectorized Gillespie at (36, 72)
    t_kin = simulate_fpt_batch(W_kin, rew_kin, [36.0, 72.0], n_traj=n_traj, seed=seed + 30)
    est_kin_raw = estimate_cumulants_and_sk(t_kin[:, 0], 36.0)
    est_kin_diff = bootstrap_diff_sk(t_kin[:, 0], t_kin[:, 1], 36.0, n_boot=300, seed=seed + 31)

    results["kinesin1"] = {
        "observable": "microscopic_medium_entropy",
        "is_synthetic": True,
        "A1": A1_kin,
        "A2": A2_kin,
        "M_kin": M_kin,
        "eps": eps_kin,
        "n_traj": n_traj,
        "theory": th_kin,
        "raw_S36": est_kin_raw,
        "diff_S36_S72": est_kin_diff,
        "exact_lifted_S36_S72": pop_36_72,
        "exact_lifted_S25_S65": pop_25_65,
        "residual_bias_ladder": ladder,
        "long_threshold_decay": long_decay,
    }
    return results


if __name__ == "__main__":
    kp_u = np.full(3, np.exp(4.0 / 6.0))
    km_u = np.full(3, np.exp(-4.0 / 6.0))
    print("Uniform 3-ring A=4, S_th=15:", exact_finite_Sth_SK(kp_u, km_u, 15.0))
    print("O(1) expansion:", asymptotic_O1_finite_Sth(kp_u, km_u, 15.0))
