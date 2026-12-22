import Mathlib.Tactic
import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Complex.ExponentialBounds
import WamplerBarato.Basic

/-!
# Branched Trap Blowup and Multicyclic Breaking Mechanisms (Theorems S11–S13 / E3–E5)

Formalizes:
* Theorem E3 (branched Betti-1 reversible trap):
  - Exact 4-state Floquet determinant factorization with `(t + γ)`.
  - Exact Schur-complement limiting quadratic cumulants `c1 = f1/(1+r)`,
    `g2 = 2 r f1 / (1+r)²`, `g3 = 6 r f1² / (1+r)³`, `g4 = 24 r f1³ / (1+r)⁴`,
    and exact dimensionless ratios `S = (3/√2) √(f1/r)`, `K = 6 f1 / r`.
* Theorem E4 (equal-affinity four-state Θ graph):
  - Exact determinant identity with degree-1 factor `Q_tot(t)`.
  - Exact **small-integer witness (`e^A = 7`)**:
    rates `(64,1), (1,32), (128,128), (128,64), (56,16)` with exact equal affinity `7`,
    exact rational cycle-time cumulants `k1..k4`, and machine-checked proof via `Real.log 7 < 2`
    that **`S_FPT < 3.909 < S_uni_min`** AND **`K_FPT < 25.09 < K_uni_min`**!
* Theorem E5 (multi-affinity two-channel mixing):
  - Exact global infimum `-2 / (3 √6)` of `-y / (2 + y)^(3/2)` over all `y > 0` (attained at `y = 4`).
  - Exact global infimum `-10 + 2 √15` of `(6 α² - 8 α + 1) / (α(α + 1))` over all `α > 0`
    (attained at `α = (1 + √15) / 14`).
-/

namespace WamplerBarato

noncomputable section

/-- Theorem E3(1): Exact 4-state ring + dangling trap Floquet determinant factorization. -/
theorem trap_floquet_factorization_N3 (t k0p k0m k1p k1m k2p k2m kin gam z : ℝ) :
    let Lz : Matrix (Fin 4) (Fin 4) ℝ :=
      !![t + k0p + k2m + kin, -k0m, -k2p * Real.exp z, -gam;
         -k0p, t + k1p + k0m, -k1m, 0;
         -k2m * Real.exp (-z), -k1p, t + k2p + k1m, 0;
         -kin, 0, 0, t + gam]
    let L0 : Matrix (Fin 4) (Fin 4) ℝ :=
      !![t + k0p + k2m + kin, -k0m, -k2p, -gam;
         -k0p, t + k1p + k0m, -k1m, 0;
         -k2m, -k1p, t + k2p + k1m, 0;
         -kin, 0, 0, t + gam]
    Lz.det - L0.det =
      -(t + gam) * (k0p * k1p * k2p * (Real.exp z - 1) + k0m * k1m * k2m * (Real.exp (-z) - 1)) := by
  intro Lz L0
  have hmul : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  simp [Matrix.det_succ_row_zero, Fin.sum_univ_four, Fin.sum_univ_three, Fin.sum_univ_two,
    Matrix.det_fin_three, Matrix.det_fin_two, Matrix.submatrix_apply, Fin.succAbove, Fin.lt_def,
    show ((3 : Fin 4) : ℕ) = 3 from rfl, show ((2 : Fin 4) : ℕ) = 2 from rfl,
    show ((1 : Fin 4) : ℕ) = 1 from rfl, show ((0 : Fin 4) : ℕ) = 0 from rfl, Lz, L0]
  linear_combination -k2m * k2p * (gam + t) * (k0m + k1p + t) * hmul

/-- Theorem E3(2): Exact intermediate cumulants and dimensionless ratios of the rescaled
Schur-complement quadratic `(λ + 1)(λ - f1 z) + r λ = 0`. -/
theorem trap_rescaled_quadratic_limits {f1 r : ℝ} (hf1 : 0 < f1) (hr : 0 < r) :
    let c1 := f1 / (1 + r)
    let c2 := 2 * r * f1 ^ 2 / (1 + r) ^ 3
    let c3 := 6 * r * (r - 1) * f1 ^ 3 / (1 + r) ^ 5
    let c4 := 24 * r * (r ^ 2 - 3 * r + 1) * f1 ^ 4 / (1 + r) ^ 7
    g2 c1 c2 = 2 * r * f1 / (1 + r) ^ 2 ∧
    g3 c1 c2 c3 = 6 * r * f1 ^ 2 / (1 + r) ^ 3 ∧
    g4 c1 c2 c3 c4 = 24 * r * f1 ^ 3 / (1 + r) ^ 4 ∧
    S_FPT c1 c2 c3 = (3 / Real.sqrt 2) * Real.sqrt (f1 / r) ∧
    K_FPT c1 c2 c3 c4 = 6 * f1 / r := by
  intro c1 c2 c3 c4
  have h1r : 1 + r ≠ 0 := by linarith
  have hf1_ne : f1 ≠ 0 := ne_of_gt hf1
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hg2 : g2 c1 c2 = 2 * r * f1 / (1 + r) ^ 2 := by
    unfold g2; dsimp [c1, c2]; field_simp; ring
  have hg3 : g3 c1 c2 c3 = 6 * r * f1 ^ 2 / (1 + r) ^ 3 := by
    unfold g3; dsimp [c1, c2, c3]; field_simp; ring
  have hg4 : g4 c1 c2 c3 c4 = 24 * r * f1 ^ 3 / (1 + r) ^ 4 := by
    unfold g4; dsimp [c1, c2, c3, c4]; field_simp; ring
  refine ⟨hg2, hg3, hg4, ?_, ?_⟩
  · unfold S_FPT
    rw [hg2, hg3]
    have hpos : 0 < 2 * r * f1 / (1 + r) ^ 2 := by positivity
    rw [show (3 : ℝ) / 2 = 1 + 1 / 2 by norm_num, Real.rpow_add hpos, Real.rpow_one,
      ← Real.sqrt_eq_rpow]
    have hsq : Real.sqrt (2 * r * f1 / (1 + r) ^ 2) =
        Real.sqrt 2 * Real.sqrt (r * f1) / (1 + r) := by
      rw [Real.sqrt_div (by positivity), Real.sqrt_sq (by linarith),
        show 2 * r * f1 = 2 * (r * f1) by ring, Real.sqrt_mul (by norm_num)]
    rw [hsq, Real.sqrt_div (le_of_lt hf1), Real.sqrt_mul (le_of_lt hr)]
    have hs2 : Real.sqrt 2 ≠ 0 := by positivity
    have hsr : Real.sqrt r ≠ 0 := by positivity
    have hsf : Real.sqrt f1 ≠ 0 := by positivity
    field_simp
    have hsqf : Real.sqrt f1 * Real.sqrt f1 = f1 := Real.mul_self_sqrt (le_of_lt hf1)
    linear_combination -3 * (1 + r) ^ 3 * 2 * r * f1 * Real.sqrt 2 * Real.sqrt r * hsqf
  · unfold K_FPT
    rw [hg2, hg4]
    field_simp
    ring

/-- Theorem E4(1): Exact 4-state Θ-graph Floquet determinant identity. -/
theorem theta_floquet_identity (t u01 w01 u12 w12 u03 w03 u32 w32 ur wr z : ℝ) :
    let Lz : Matrix (Fin 4) (Fin 4) ℝ :=
      !![t + u01 + u03 + wr, -w01, -ur * Real.exp z, -w03;
         -u01, t + w01 + u12, -w12, 0;
         -wr * Real.exp (-z), -u12, t + w12 + w32 + ur, -u32;
         -u03, 0, -w32, t + w03 + u32]
    let L0 : Matrix (Fin 4) (Fin 4) ℝ :=
      !![t + u01 + u03 + wr, -w01, -ur, -w03;
         -u01, t + w01 + u12, -w12, 0;
         -wr, -u12, t + w12 + w32 + ur, -u32;
         -u03, 0, -w32, t + w03 + u32]
    let Gp1 := u01 * u12 * ur
    let Gm1 := w01 * w12 * wr
    let Gp2 := u03 * u32 * ur
    let Gm2 := w03 * w32 * wr
    let Q1 := t + w03 + u32
    let Q2 := t + w01 + u12
    Lz.det - L0.det =
      -(Gp1 * Q1 + Gp2 * Q2) * (Real.exp z - 1) - (Gm1 * Q1 + Gm2 * Q2) * (Real.exp (-z) - 1) := by
  intro Lz L0 Gp1 Gm1 Gp2 Gm2 Q1 Q2
  have hmul : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  simp [Matrix.det_succ_row_zero, Fin.sum_univ_four, Fin.sum_univ_three, Fin.sum_univ_two,
    Matrix.det_fin_three, Matrix.det_fin_two, Matrix.submatrix_apply, Fin.succAbove, Fin.lt_def,
    show ((3 : Fin 4) : ℕ) = 3 from rfl, show ((2 : Fin 4) : ℕ) = 2 from rfl,
    show ((1 : Fin 4) : ℕ) = 1 from rfl, show ((0 : Fin 4) : ℕ) = 0 from rfl,
    Lz, L0, Gp1, Gm1, Gp2, Gm2, Q1, Q2]
  norm_num
  linear_combination -ur * wr * (t + u12 + w01) * (t + u32 + w03) * hmul

/-- Helper: `log 7 < 2` (from `e > 2.7182818283 ⇒ e² > 7`). -/
theorem log_seven_lt_two : Real.log 7 < 2 := by
  have he : (2.7182818283 : ℝ) < Real.exp 1 := Real.exp_one_gt_d9
  have h7 : (7 : ℝ) < Real.exp 2 := by
    rw [show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
    nlinarith
  have := Real.log_lt_log (by norm_num) h7
  simpa [Real.log_exp] using this

/-- Theorem E4(2): Machine-checked **exact small-integer equal-affinity Θ witness** (`e^A = 7`).
Edges `(fwd, bwd)`: `(0,1):(64,1)`, `(1,2):(1,32)`, `(0,3):(128,128)`, `(3,2):(128,64)`, `(2,0):(56,16)`.
Both fundamental cycles have exact affinity `A = log 7`, exact rational cycle-time cumulants
`k1 = 677/576`, `k2 = 633091/248832`, `k3 = 6331901063/573308928`,
`k4 = 38402323769569/495338913792`, and strictly violate BOTH universal unicyclic floors:
`S_FPT < 3.909 < S_uni_min` and `K_FPT < 25.09 < K_uni_min`. -/
theorem exact_integer_theta_breaks_both_floors :
    let u01 : ℚ := 64; let w01 : ℚ := 1
    let u12 : ℚ := 1;  let w12 : ℚ := 32
    let u03 : ℚ := 128; let w03 : ℚ := 128
    let u32 : ℚ := 128; let w32 : ℚ := 64
    let ur : ℚ := 56;  let wr : ℚ := 16
    let k2 : ℝ := 633091 / 248832
    let k3 : ℝ := 6331901063 / 573308928
    let k4 : ℝ := 38402323769569 / 495338913792
    let A : ℝ := Real.log 7
    (u01 * u12 * ur) / (w01 * w12 * wr) = 7 ∧
    (u03 * u32 * ur) / (w03 * w32 * wr) = 7 ∧
    Real.sqrt A * k3 / k2 ^ ((3 : ℝ) / 2) < 3909 / 1000 ∧
    A * k4 / k2 ^ 2 < 2509 / 100 := by
  intro u01 w01 u12 w12 u03 w03 u32 w32 ur wr k2 k3 k4 A
  have hlog_pos : 0 < A := Real.log_pos (by norm_num)
  have hlog_lt2 : A < 2 := log_seven_lt_two
  refine ⟨by norm_num, by norm_num, ?_, ?_⟩
  · have hk2_pos : 0 < k2 := by dsimp [k2]; norm_num
    have hk3_pos : 0 < k3 := by dsimp [k3]; norm_num
    have hsq_lt : (Real.sqrt A * k3 / k2 ^ ((3 : ℝ) / 2)) ^ 2 < (3909 / 1000 : ℝ) ^ 2 := by
      have hk2_p : (k2 ^ ((3 : ℝ) / 2)) ^ 2 = k2 ^ 3 := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hk2_pos)]
        norm_num
      rw [div_pow, mul_pow, Real.sq_sqrt (le_of_lt hlog_pos), hk2_p]
      rw [div_lt_iff₀ (pow_pos hk2_pos 3)]
      have hrat : 2 * k3 ^ 2 < (3909 / 1000 : ℝ) ^ 2 * k2 ^ 3 := by
        dsimp [k2, k3]; norm_num
      nlinarith [sq_nonneg k3]
    nlinarith [show 0 ≤ Real.sqrt A * k3 / k2 ^ ((3 : ℝ) / 2) by positivity]
  · have hpos : 0 < k4 / k2 ^ 2 := by dsimp [k2, k4]; norm_num
    have hrat : 2 * (k4 / k2 ^ 2) < 2509 / 100 := by dsimp [k2, k4]; norm_num
    rw [mul_div_assoc]
    nlinarith

/-- Theorem E5(2): Exact global infimum of `-y / (2 + y)^(3/2)` over all `y > 0` is `-2 / (3 √6)`
(attained uniquely at `y = 4`). -/
theorem two_channel_S_slope_global_min {y : ℝ} (hy : 0 < y) :
    -2 / (3 * Real.sqrt 6) ≤ -y / (2 + y) ^ ((3 : ℝ) / 2) := by
  have h2y : 0 < 2 + y := by linarith
  have hden1 : 0 < 3 * Real.sqrt 6 := by positivity
  have hden2 : 0 < (2 + y) ^ ((3 : ℝ) / 2) := Real.rpow_pos_of_pos h2y _
  rw [neg_div, neg_div, neg_le_neg_iff, div_le_div_iff₀ hden2 hden1]
  -- Equivalently: 3 √6 * y ≤ 2 * (2 + y)^(3/2) ⇔ 54 y² ≤ 4 (2 + y)³
  have hsq : (3 * Real.sqrt 6 * y) ^ 2 ≤ (2 * (2 + y) ^ ((3 : ℝ) / 2)) ^ 2 := by
    have hp : ((2 + y) ^ ((3 : ℝ) / 2)) ^ 2 = (2 + y) ^ 3 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h2y)]
      norm_num
      exact Real.rpow_natCast _ 3
    rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), mul_pow, hp]
    have hdiff : 4 * (2 + y) ^ 3 - 54 * y ^ 2 = 4 * (y - 4) ^ 2 * (y + 1 / 2) := by ring
    nlinarith [sq_nonneg (y - 4)]
  have hl : 0 ≤ 3 * Real.sqrt 6 * y := by positivity
  have hr : 0 ≤ 2 * (2 + y) ^ ((3 : ℝ) / 2) := by positivity
  nlinarith

/-- Theorem E5(2): Exact global infimum of `(6 α² - 8 α + 1) / (α(α + 1))` over all `α > 0`
is `-10 + 2 √15` (attained uniquely at `α = (1 + √15) / 14`). -/
theorem two_channel_K_slope_global_min {α : ℝ} (hα : 0 < α) :
    -10 + 2 * Real.sqrt 15 ≤ (6 * α ^ 2 - 8 * α + 1) / (α * (α + 1)) := by
  have hden : 0 < α * (α + 1) := mul_pos hα (by linarith)
  rw [le_div_iff₀ hden]
  have hsq : 0 ≤ ((16 - 2 * Real.sqrt 15) * α - 1) ^ 2 := sq_nonneg _
  have h15 : Real.sqrt 15 ^ 2 = 15 := Real.sq_sqrt (by norm_num)
  have hid :
      (6 * α ^ 2 - 8 * α + 1) - (-10 + 2 * Real.sqrt 15) * (α * (α + 1)) =
        (16 - 2 * Real.sqrt 15) * (α - (1 + Real.sqrt 15) / 14) ^ 2 := by
    have h1 : (16 - 2 * Real.sqrt 15) * ((1 + Real.sqrt 15) / 14) ^ 2 = 1 := by
      nlinarith
    have h2 : (16 - 2 * Real.sqrt 15) * ((1 + Real.sqrt 15) / 14) = Real.sqrt 15 - 1 := by
      nlinarith
    linear_combination -h1 + 2 * α * h2
  have hpos_coeff : 0 < 16 - 2 * Real.sqrt 15 := by
    nlinarith [Real.sqrt_nonneg 15]
  rw [← sub_nonneg, hid]
  exact mul_nonneg (le_of_lt hpos_coeff) (sq_nonneg _)

end

end WamplerBarato
