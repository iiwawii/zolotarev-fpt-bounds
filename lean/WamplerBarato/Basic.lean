import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Basic Definitions and Exact Algebraic Identities

Defines:
* Current-to-FPT cumulant map `g2`, `g3`, `g4` and standardized shape parameters `S_FPT`, `K_FPT`.
* Normalized Floquet-discriminant cumulants `T2_from_u`, `T3_from_u`, `T4_from_u`.
* Closed-form uniform-ring skewness `s_unif` and excess kurtosis `k_unif`.
* Exact scale-invariance and positivity theorems.
-/

namespace WamplerBarato

noncomputable section

/-- Threshold-scaled FPT variance from entropy-tilted current cumulants `(c1, c2)`. -/
def g2 (c1 c2 : ℝ) : ℝ := c2 / c1

/-- Threshold-scaled FPT third cumulant from `(c1, c2, c3)`. -/
def g3 (c1 c2 c3 : ℝ) : ℝ := (3 * c2 ^ 2 - c1 * c3) / c1 ^ 2

/-- Threshold-scaled FPT fourth cumulant from `(c1, c2, c3, c4)`. -/
def g4 (c1 c2 c3 c4 : ℝ) : ℝ :=
  (15 * c2 ^ 3 - 10 * c1 * c2 * c3 + c1 ^ 2 * c4) / c1 ^ 3

/-- Threshold-scaled FPT skewness from `(c1, c2, c3)`. -/
def S_FPT (c1 c2 c3 : ℝ) : ℝ :=
  g3 c1 c2 c3 / (g2 c1 c2) ^ ((3 : ℝ) / 2)

/-- Threshold-scaled FPT excess kurtosis from `(c1, c2, c3, c4)`. -/
def K_FPT (c1 c2 c3 c4 : ℝ) : ℝ :=
  g4 c1 c2 c3 c4 / (g2 c1 c2) ^ 2

/-- Exact simplified algebraic formula for `S_FPT` when `c1 > 0, c2 > 0`. -/
theorem S_FPT_eq {c1 c2 c3 : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) :
    S_FPT c1 c2 c3 = (3 * c2 ^ 2 - c1 * c3) / (Real.sqrt c1 * c2 ^ ((3 : ℝ) / 2)) := by
  unfold S_FPT g2 g3
  have h1 : (c2 / c1) ^ ((3 : ℝ) / 2) = c2 ^ ((3 : ℝ) / 2) / c1 ^ ((3 : ℝ) / 2) :=
    Real.div_rpow (le_of_lt hc2) (le_of_lt hc1) _
  have hsq : c1 ^ ((3 : ℝ) / 2) = c1 * Real.sqrt c1 := by
    rw [show (3 : ℝ) / 2 = 1 + 1 / 2 by norm_num, Real.rpow_add hc1, Real.rpow_one,
      ← Real.sqrt_eq_rpow]
  rw [h1, hsq]
  have hc1_ne : c1 ≠ 0 := ne_of_gt hc1
  have hsq_ne : Real.sqrt c1 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hc1)
  have hc2p_ne : c2 ^ ((3 : ℝ) / 2) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hc2 _)
  field_simp
  rw [show (3 * c2 ^ 2 - c1 * c3) * (c1 * Real.sqrt c1) * (Real.sqrt c1 * c2 ^ ((3 : ℝ) / 2)) =
      (3 * c2 ^ 2 - c1 * c3) * (c1 * Real.sqrt c1 ^ 2 * c2 ^ ((3 : ℝ) / 2)) by ring,
    Real.sq_sqrt (le_of_lt hc1)]
  ring

/-- Exact simplified algebraic formula for `K_FPT` when `c1 > 0, c2 > 0`. -/
theorem K_FPT_eq {c1 c2 c3 c4 : ℝ} (hc1 : 0 < c1) (hc2 : 0 < c2) :
    K_FPT c1 c2 c3 c4 =
      (15 * c2 ^ 3 - 10 * c1 * c2 * c3 + c1 ^ 2 * c4) / (c1 * c2 ^ 2) := by
  unfold K_FPT g2 g4
  have hc1_ne : c1 ≠ 0 := ne_of_gt hc1
  have hc2_ne : c2 ≠ 0 := ne_of_gt hc2
  field_simp
  ring

/-- Time-rescaling invariance of `S_FPT` under `c_k ↦ α * c_k` (`α > 0`). -/
theorem S_FPT_scale_invariant {α c1 c2 c3 : ℝ} (hα : 0 < α) (hc1 : 0 < c1) (_hc2 : 0 < c2) :
    S_FPT (α * c1) (α * c2) (α * c3) = S_FPT c1 c2 c3 := by
  unfold S_FPT g2 g3
  have hα_ne : α ≠ 0 := ne_of_gt hα
  have hc1_ne : c1 ≠ 0 := ne_of_gt hc1
  have h1 : α * c2 / (α * c1) = c2 / c1 := by field_simp; ring
  have h2 : (3 * (α * c2) ^ 2 - α * c1 * (α * c3)) / (α * c1) ^ 2 =
      (3 * c2 ^ 2 - c1 * c3) / c1 ^ 2 := by field_simp; ring
  rw [h1, h2]

/-- Time-rescaling invariance of `K_FPT` under `c_k ↦ α * c_k` (`α > 0`). -/
theorem K_FPT_scale_invariant {α c1 c2 c3 c4 : ℝ} (hα : 0 < α) (hc1 : 0 < c1) (_hc2 : 0 < c2) :
    K_FPT (α * c1) (α * c2) (α * c3) (α * c4) = K_FPT c1 c2 c3 c4 := by
  unfold K_FPT g2 g4
  have hα_ne : α ≠ 0 := ne_of_gt hα
  have hc1_ne : c1 ≠ 0 := ne_of_gt hc1
  have h1 : α * c2 / (α * c1) = c2 / c1 := by field_simp; ring
  have h2 : (15 * (α * c2) ^ 3 - 10 * (α * c1) * (α * c2) * (α * c3) + (α * c1) ^ 2 * (α * c4)) /
      (α * c1) ^ 3 = (15 * c2 ^ 3 - 10 * c1 * c2 * c3 + c1 ^ 2 * c4) / c1 ^ 3 := by field_simp; ring
  rw [h1, h2]

/-- Exact normalized Floquet-discriminant cumulant `T2 = c - 2 u2`. -/
def T2_from_u (c u2 : ℝ) : ℝ := c - 2 * u2

/-- Exact normalized Floquet-discriminant cumulant `T3 = 3 c v - 1 + 6 u3`. -/
def T3_from_u (c u2 u3 : ℝ) : ℝ := 3 * c * T2_from_u c u2 - 1 + 6 * u3

/-- Exact normalized Floquet-discriminant cumulant `T4`. -/
def T4_from_u (c u2 u3 u4 : ℝ) : ℝ :=
  let v := T2_from_u c u2
  3 * c * v ^ 2 + (12 * c ^ 2 - 6) * v - 3 * c + 24 * (c * u3 - u4)

/-- Closed-form uniform-ring skewness `s(a) = √a (3 c_a² - 1) / c_a^(3/2)` (`c_a = coth(a/2)`). -/
def s_unif (a : ℝ) : ℝ :=
  let ca := Real.cosh (a / 2) / Real.sinh (a / 2)
  Real.sqrt a * (3 * ca ^ 2 - 1) / ca ^ ((3 : ℝ) / 2)

/-- Closed-form uniform-ring excess kurtosis `k(a) = a (15 c_a - 9 / c_a)` (`c_a = coth(a/2)`). -/
def k_unif (a : ℝ) : ℝ :=
  let ca := Real.cosh (a / 2) / Real.sinh (a / 2)
  a * (15 * ca - 9 / ca)

/-- Positivity of `coth(a/2) > 1` for `a > 0`. -/
theorem coth_half_gt_one {a : ℝ} (ha : 0 < a) :
    1 < Real.cosh (a / 2) / Real.sinh (a / 2) := by
  have hsh : 0 < Real.sinh (a / 2) := by
    rw [Real.sinh_eq]
    have h1 : Real.exp (-(a / 2)) < Real.exp (a / 2) := Real.exp_lt_exp.mpr (by linarith)
    linarith
  rw [one_lt_div hsh]
  have h1 : Real.exp (-(a / 2)) < Real.exp (a / 2) := Real.exp_lt_exp.mpr (by linarith)
  rw [Real.sinh_eq, Real.cosh_eq]
  have hexp_pos : 0 < Real.exp (-(a / 2)) := Real.exp_pos _
  linarith

/-- Strict positivity of uniform-ring skewness `s(a) > 0` for all `a > 0`. -/
theorem s_unif_pos {a : ℝ} (ha : 0 < a) : 0 < s_unif a := by
  unfold s_unif
  have hc : 1 < Real.cosh (a / 2) / Real.sinh (a / 2) := coth_half_gt_one ha
  have hc_pos : 0 < Real.cosh (a / 2) / Real.sinh (a / 2) := by linarith
  have hnum : 0 < 3 * (Real.cosh (a / 2) / Real.sinh (a / 2)) ^ 2 - 1 := by nlinarith
  exact div_pos (mul_pos (Real.sqrt_pos.mpr ha) hnum) (Real.rpow_pos_of_pos hc_pos _)

/-- Strict positivity of uniform-ring excess kurtosis `k(a) > 0` for all `a > 0`. -/
theorem k_unif_pos {a : ℝ} (ha : 0 < a) : 0 < k_unif a := by
  unfold k_unif
  have hc : 1 < Real.cosh (a / 2) / Real.sinh (a / 2) := coth_half_gt_one ha
  have hc_pos : 0 < Real.cosh (a / 2) / Real.sinh (a / 2) := by linarith
  have hinner : 0 < 15 * (Real.cosh (a / 2) / Real.sinh (a / 2)) -
      9 / (Real.cosh (a / 2) / Real.sinh (a / 2)) := by
    set ca := Real.cosh (a / 2) / Real.sinh (a / 2)
    have hmul : 0 < (15 * ca - 9 / ca) * ca := by
      have hne : ca ≠ 0 := ne_of_gt hc_pos
      have : (15 * ca - 9 / ca) * ca = 15 * ca ^ 2 - 9 := by field_simp; ring
      rw [this]
      nlinarith
    exact pos_of_mul_pos_left hmul (le_of_lt hc_pos)
  exact mul_pos ha hinner

end

end WamplerBarato
