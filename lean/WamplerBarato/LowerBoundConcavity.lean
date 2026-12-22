import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Lower-Bound Strict Concavity (Theorem S4) and Exact N = 2 Upper Bounds (Theorem S7(1))

Formalizes:
* `T3_second_deriv_lt`: Along `Z_{m,h}` (`m ≥ 2`), `T3''(v) < -3(m-1)/2 < 0`.
* `T4_second_deriv_lt`: Along `Z_{m,h}` (`m ≥ 2`), `T4''(v) < -6(m-2)v ≤ 0`.
* `stationary_S_second_deriv_neg` and `stationary_K_second_deriv_neg`: strict concavity at any
  interior stationary point, barring any interior local minimum.
* Exact `N = 2` skewness and excess-kurtosis global maximization on `[v2, c)`.
-/

namespace WamplerBarato

open scoped BigOperators

noncomputable section

/-- Exact bound on `u3''(v)` along the lower Zolotarev branch `Z_{m,h}` (`m ≥ 2`):
`-(1/4) ∑_{j=1}^{m-1} 1 / (1 - rm / rj) < -(m-1)/4`. -/
theorem u3_second_deriv_lt {n : ℕ} (hn : 0 < n) (r : Fin n → ℝ) (rm : ℝ)
    (hrm : 0 < rm) (hlt : ∀ j, rm < r j) :
    -(1 / 4 : ℝ) * (∑ j : Fin n, 1 / (1 - rm / r j)) < -(n : ℝ) / 4 := by
  have hterm : ∀ j : Fin n, 1 < 1 / (1 - rm / r j) := by
    intro j
    have hrj : 0 < r j := lt_trans hrm (hlt j)
    have hdiv_pos : 0 < rm / r j := div_pos hrm hrj
    have hdiv_lt : rm / r j < 1 := (div_lt_one hrj).mpr (hlt j)
    rw [one_lt_div (by linarith)]
    linarith
  have hsum : (n : ℝ) < ∑ j : Fin n, 1 / (1 - rm / r j) := by
    have : (∑ _j : Fin n, (1 : ℝ)) < ∑ j : Fin n, 1 / (1 - rm / r j) :=
      Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩)
        (fun j _ => hterm j)
    simpa using this
  linarith

/-- Theorem S4(3), skewness: `T3''(v) = 6 u3''(v) < -3(m-1)/2 < 0` for `m ≥ 2` (`n = m - 1 ≥ 1`). -/
theorem T3_second_deriv_lt {n : ℕ} (hn : 0 < n) (r : Fin n → ℝ) (rm : ℝ)
    (hrm : 0 < rm) (hlt : ∀ j, rm < r j) :
    6 * (-(1 / 4 : ℝ) * ∑ j : Fin n, 1 / (1 - rm / r j)) < -3 * (n : ℝ) / 2 := by
  have h := u3_second_deriv_lt hn r rm hrm hlt
  linarith

/-- Theorem S4(3), kurtosis: `T4''(v) = 6c + 24 φ''(v) < -6(m-2)v ≤ 0` for `m ≥ 2` (`n = m - 1 ≥ 1`). -/
theorem T4_second_deriv_lt {n : ℕ} (hn : 0 < n) (r : Fin n → ℝ) (rm s c v : ℝ)
    (hrm : 0 < rm) (hs : 0 < s) (hv : 0 < v)
    (hlt : ∀ j, rm < r j)
    (hE1 : s * (∑ j : Fin n, r j) < c - v) :
    let E1 := ∑ j : Fin n, r j
    let phi_dd := -(1 / 4 : ℝ) * ∑ j : Fin n, (c - s * (E1 - r j)) / (1 - rm / r j)
    6 * c + 24 * phi_dd < -6 * ((n : ℝ) - 1) * v := by
  intro E1 phi_dd
  have hc_sub_pos : ∀ j : Fin n, 0 < c - s * (E1 - r j) := by
    intro j
    have hrj : 0 < r j := lt_trans hrm (hlt j)
    have h1 : s * (E1 - r j) < s * E1 := by nlinarith
    linarith
  have hterm : ∀ j : Fin n, c - s * (E1 - r j) < (c - s * (E1 - r j)) / (1 - rm / r j) := by
    intro j
    have hrj : 0 < r j := lt_trans hrm (hlt j)
    have hdiv_pos : 0 < rm / r j := div_pos hrm hrj
    have hdiv_lt : rm / r j < 1 := (div_lt_one hrj).mpr (hlt j)
    rw [lt_div_iff₀ (by linarith)]
    nlinarith [hc_sub_pos j]
  have hsum_gt :
      ∑ j : Fin n, (c - s * (E1 - r j)) <
        ∑ j : Fin n, (c - s * (E1 - r j)) / (1 - rm / r j) :=
    Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩)
      (fun j _ => hterm j)
  have hsum_eval :
      ∑ j : Fin n, (c - s * (E1 - r j)) = (n : ℝ) * c - ((n : ℝ) - 1) * (s * E1) := by
    have h1 : ∑ j : Fin n, (c - s * (E1 - r j)) =
        (∑ _j : Fin n, c) - s * ∑ j : Fin n, (E1 - r j) := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
    have h2 : ∑ j : Fin n, (E1 - r j) = (n : ℝ) * E1 - E1 := by
      rw [Finset.sum_sub_distrib]
      simp [E1]
    rw [h1, h2]
    simp
    ring
  have hn_ge1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hbound : c + ((n : ℝ) - 1) * v ≤ (n : ℝ) * c - ((n : ℝ) - 1) * (s * E1) := by
    nlinarith
  dsimp [phi_dd]
  linarith

/-- At any interior stationary point `v0 > 0` with `T3 > 0` and `T3'' < 0`,
`v0 * T3'' - 3 * T3 / (4 * v0) < 0` (barring local minima of `S_FPT`). -/
theorem stationary_S_second_deriv_neg {v0 T3 T3dd : ℝ}
    (hv0 : 0 < v0) (hT3 : 0 < T3) (hT3dd : T3dd < 0) :
    v0 * T3dd - 3 * T3 / (4 * v0) < 0 := by
  have h1 : v0 * T3dd < 0 := mul_neg_of_pos_of_neg hv0 hT3dd
  have h2 : 0 < 3 * T3 / (4 * v0) := div_pos (by linarith) (by linarith)
  linarith

/-- At any interior stationary point `v0 > 0` with `T4 > 0` and `T4'' ≤ 0`,
`v0 * T4'' - 2 * T4 / v0 < 0` (barring local minima of `K_FPT`). -/
theorem stationary_K_second_deriv_neg {v0 T4 T4dd : ℝ}
    (hv0 : 0 < v0) (hT4 : 0 < T4) (hT4dd : T4dd ≤ 0) :
    v0 * T4dd - 2 * T4 / v0 < 0 := by
  have h1 : v0 * T4dd ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hv0) hT4dd
  have h2 : 0 < 2 * T4 / v0 := div_pos (by linarith) hv0
  linarith

/-- Exact `N = 2` skewness upper bound: for all `c > 1` and `v > 0`,
`(3 c v - 1) / v^(3/2) ≤ 2 c^(3/2)` with equality iff `v = 1 / c` (Theorem S7(1)). -/
theorem N2_skewness_le {c v : ℝ} (hc : 1 < c) (hv : 0 < v) :
    (3 * c * v - 1) / v ^ ((3 : ℝ) / 2) ≤ 2 * c ^ ((3 : ℝ) / 2) := by
  have hc_pos : 0 < c := by linarith
  have hsq : 0 ≤ (Real.sqrt (c * v) - 1) ^ 2 * (2 * Real.sqrt (c * v) + 1) := by
    apply mul_nonneg (sq_nonneg _)
    positivity
  have hexp : 3 * c * v - 1 ≤ 2 * (c * v) ^ ((3 : ℝ) / 2) := by
    have hp : (c * v) ^ ((3 : ℝ) / 2) = c * v * Real.sqrt (c * v) := by
      rw [show (3 : ℝ) / 2 = 1 + 1 / 2 by norm_num, Real.rpow_add (mul_pos hc_pos hv),
        Real.rpow_one, ← Real.sqrt_eq_rpow]
    rw [hp]
    have hcv_sq : Real.sqrt (c * v) ^ 2 = c * v := Real.sq_sqrt (le_of_lt (mul_pos hc_pos hv))
    have hcv_cub : Real.sqrt (c * v) ^ 3 = c * v * Real.sqrt (c * v) := by
      calc Real.sqrt (c * v) ^ 3 = Real.sqrt (c * v) ^ 2 * Real.sqrt (c * v) := by ring
      _ = c * v * Real.sqrt (c * v) := by rw [hcv_sq]
    nlinarith
  rw [div_le_iff₀ (Real.rpow_pos_of_pos hv _)]
  rw [Real.mul_rpow (le_of_lt hc_pos) (le_of_lt hv)] at hexp
  linarith

/-- Exact `N = 2` kurtosis upper bound: for all `c > 1` and `v > 0`,
`(3 c v² + (12 c² - 6) v - 3 c) / v² ≤ 3 (4 c⁴ - 3 c² + 1) / c` with equality iff
`v = c / (2 c² - 1)` (Theorem S7(1)). -/
theorem N2_kurtosis_le {c v : ℝ} (hc : 1 < c) (hv : 0 < v) :
    (3 * c * v ^ 2 + (12 * c ^ 2 - 6) * v - 3 * c) / v ^ 2 ≤
      3 * (4 * c ^ 4 - 3 * c ^ 2 + 1) / c := by
  have hc_pos : 0 < c := by linarith
  rw [div_le_div_iff₀ (sq_pos_of_pos hv) hc_pos]
  have hdiff :
      3 * (4 * c ^ 4 - 3 * c ^ 2 + 1) * v ^ 2 -
        c * (3 * c * v ^ 2 + (12 * c ^ 2 - 6) * v - 3 * c) =
      3 * ((2 * c ^ 2 - 1) * v - c) ^ 2 := by ring
  linarith [sq_nonneg ((2 * c ^ 2 - 1) * v - c)]

/-- Exact equality characterization for `N = 2` kurtosis maximum at `v = c / (2 c² - 1)`. -/
theorem N2_kurtosis_eq_iff {c v : ℝ} (hc : 1 < c) (hv : 0 < v) :
    (3 * c * v ^ 2 + (12 * c ^ 2 - 6) * v - 3 * c) / v ^ 2 =
      3 * (4 * c ^ 4 - 3 * c ^ 2 + 1) / c ↔
      v = c / (2 * c ^ 2 - 1) := by
  have hc_pos : 0 < c := by linarith
  have hden_pos : 0 < 2 * c ^ 2 - 1 := by nlinarith
  rw [div_eq_div_iff (ne_of_gt (sq_pos_of_pos hv)) (ne_of_gt hc_pos)]
  constructor
  · intro heq
    have hsq : ((2 * c ^ 2 - 1) * v - c) ^ 2 = 0 := by linarith
    have hz : (2 * c ^ 2 - 1) * v = c := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
    exact (eq_div_iff (ne_of_gt hden_pos)).mpr (by linarith)
  · intro hv_eq
    have hz : (2 * c ^ 2 - 1) * v = c := by
      rw [hv_eq]
      field_simp
    nlinarith

end

end WamplerBarato
