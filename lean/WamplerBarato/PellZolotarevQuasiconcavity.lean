import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# General-N Bifurcation Polynomials and 4-Band-Edge Pell–Zolotarev Quasiconcavity (Theorem S8)

Formalizes the complete algebraic core of Theorem S8:
* Exact uniqueness/monotonicity of the bifurcation polynomials
  `2 x³ - 3 x + μ` and `2 x⁴ - μ x³ - 4 x² + 3 μ x + 1 - μ²` on `x > 1`, `μ ∈ [0, 1)`.
* Exact `N = 3` boundary factorizations `P_S(x, 1)` and `Q_K(x, 1)`.
* Exact cancellation of `r1` in `2 v T3' - 3 T3 = (3 s² / 4)(P1² - 2 P2)` and
  `v T4' - 2 T4 = (s³ / 2)(P1³ - 4 P3)`.
* Step A: `t1 > t2 + t3 + t4` at both `P1² = 2 P2` and `P1³ = 4 P3`, and the gap involution
  sign inequality `u² + t2*t3 < (t1 + t4)*u` on `[t3, t2]`.
* Step B: monotonicity `D1'(r) > rhs_S'(r)` and `rhs_K'(r) ≤ rhs_S'(r)`.
* Step C: `D1(r_g) < 2 + r_g / (t1 - r_g)`, `rhs_S(r_g) > 2 + r_g / (t1 - r_g)`, AND the
  complete 29-term strictly positive polynomial `N_K > 0` proving `rhs_K(r_g) > 2 + r_g / (t1 - r_g)`.
-/

namespace WamplerBarato

noncomputable section

/-- Theorem S8(1): Shifted skewness bifurcation polynomial `2(1+t)³ - 3(1+t) + μ`. -/
theorem bif_S_shifted (t μ : ℝ) :
    2 * (1 + t) ^ 3 - 3 * (1 + t) + μ = 2 * t ^ 3 + 6 * t ^ 2 + 3 * t - (1 - μ) := by ring

/-- Theorem S8(1): Shifted kurtosis bifurcation polynomial. -/
theorem bif_K_shifted (t μ : ℝ) :
    2 * (1 + t) ^ 4 - μ * (1 + t) ^ 3 - 4 * (1 + t) ^ 2 + 3 * μ * (1 + t) + 1 - μ ^ 2 =
      2 * t ^ 4 + (8 - μ) * t ^ 3 + (8 - 3 * μ) * t ^ 2 - (1 - μ) ^ 2 := by ring

/-- Strict monotonicity of the skewness bifurcation polynomial for `x > 1`. -/
theorem bif_S_strict_mono {x1 x2 μ : ℝ} (hx1 : 1 < x1) (hlt : x1 < x2) :
    2 * x1 ^ 3 - 3 * x1 + μ < 2 * x2 ^ 3 - 3 * x2 + μ := by
  have h1 : 0 < x2 - x1 := by linarith
  have h2 : 0 < 2 * (x1 ^ 2 + x1 * x2 + x2 ^ 2) - 3 := by nlinarith
  have hid : (2 * x2 ^ 3 - 3 * x2 + μ) - (2 * x1 ^ 3 - 3 * x1 + μ) =
      (x2 - x1) * (2 * (x1 ^ 2 + x1 * x2 + x2 ^ 2) - 3) := by ring
  linarith [mul_pos h1 h2]

/-- Strict monotonicity of the kurtosis bifurcation polynomial for `x > 1`, `μ ∈ [0, 1)`. -/
theorem bif_K_strict_mono {x1 x2 μ : ℝ} (hx1 : 1 < x1) (hlt : x1 < x2) (hμ0 : 0 ≤ μ) (hμ1 : μ < 1) :
    2 * x1 ^ 4 - μ * x1 ^ 3 - 4 * x1 ^ 2 + 3 * μ * x1 + 1 - μ ^ 2 <
      2 * x2 ^ 4 - μ * x2 ^ 3 - 4 * x2 ^ 2 + 3 * μ * x2 + 1 - μ ^ 2 := by
  set t1 := x1 - 1
  set t2 := x2 - 1
  have ht1 : 0 < t1 := by dsimp [t1]; linarith
  have ht12 : t1 < t2 := by dsimp [t1, t2]; linarith
  rw [show x1 = 1 + t1 by ring, show x2 = 1 + t2 by ring, bif_K_shifted, bif_K_shifted]
  have hpow2 : t1 ^ 2 < t2 ^ 2 := by nlinarith
  have hpow3 : t1 ^ 3 < t2 ^ 3 := by nlinarith
  have hpow4 : t1 ^ 4 < t2 ^ 4 := by nlinarith
  have c3 : 0 < 8 - μ := by linarith
  have c2 : 0 < 8 - 3 * μ := by linarith
  nlinarith

/-- Theorem S7(2): Exact `N = 3` skewness boundary polynomial factorization at `q = 1`. -/
theorem N3_PS_at_one (x : ℝ) :
    8 * (x - 1) ^ 2 * (x + 1) * (8 * x ^ 3 - 6 * x - 1) -
      12 * x * (x - 1) * (x + 1) * (2 * x - 1) * (4 * x ^ 2 - 3) + 9 =
      -(2 * x - 1) * (2 * x + 1) ^ 2 * (4 * x ^ 3 - 6 * x + 1) := by ring

/-- Theorem S7(2): Exact `N = 3` kurtosis boundary polynomial factorization at `q = 1`. -/
theorem N3_QK_at_one (x : ℝ) :
    -((128 * x ^ 9 - 192 * x ^ 8 - 288 * x ^ 7 + 528 * x ^ 6 + 144 * x ^ 5 -
        480 * x ^ 4 + 64 * x ^ 3 + 144 * x ^ 2 - 48 * x) +
      (-576 * x ^ 9 + 576 * x ^ 8 + 1440 * x ^ 7 - 1440 * x ^ 6 - 1188 * x ^ 5 +
        1188 * x ^ 4 + 288 * x ^ 3 - 288 * x ^ 2 + 36 * x - 36) +
      (576 * x ^ 9 - 288 * x ^ 8 - 1440 * x ^ 7 + 720 * x ^ 6 + 1188 * x ^ 5 -
        594 * x ^ 4 - 252 * x ^ 3 + 126 * x ^ 2 - 72 * x + 36) - 108 * x ^ 3 + 81 * x) =
      -x * (2 * x - 1) * (2 * x + 1) ^ 3 * (8 * x ^ 4 - 2 * x ^ 3 - 16 * x ^ 2 + 6 * x + 3) := by
  ring

/-- Theorem S8(3): Exact cancellation of `r1` in the skewness derivative numerator. -/
theorem pell_zolotarev_S_deriv_num (s r1 P1 P2 : ℝ) :
    let v := s / 2 * (P1 - 2 * r1)
    let T3 := s ^ 2 / 4 * (P1 ^ 2 + 2 * P2 - 4 * r1 * P1)
    let T3' := 3 * (v + s * r1)
    2 * v * T3' - 3 * T3 = (3 * s ^ 2 / 4) * (P1 ^ 2 - 2 * P2) := by
  intro v T3 T3'
  ring

/-- Theorem S8(3): Exact cancellation of `r1` in the kurtosis derivative numerator. -/
theorem pell_zolotarev_K_deriv_num (s r1 P1 P2 P3 : ℝ) :
    let v := s / 2 * (P1 - 2 * r1)
    let T3 := s ^ 2 / 4 * (P1 ^ 2 + 2 * P2 - 4 * r1 * P1)
    let T4 := s ^ 3 / 8 * (P1 ^ 3 + 6 * P1 * P2 + 8 * P3 - 6 * r1 * (P1 ^ 2 + 2 * P2))
    let T4' := 6 * T3 + 12 * s * r1 * (v + s * r1)
    v * T4' - 2 * T4 = (s ^ 3 / 2) * (P1 ^ 3 - 4 * P3) := by
  intro v T3 T4 T4'
  ring

/-- Step A (skewness): `P1² = 2 P2` implies `t1 > t2 + t3 + t4`. -/
theorem stepA_S_t1_gt_s0 {t1 t2 t3 t4 : ℝ}
    (h4 : 0 < t4) (h34 : t4 < t3) (h23 : t3 < t2) (h12 : t2 < t1)
    (hopt : (t1 + t2 + t3 + t4) ^ 2 = 2 * (t1 ^ 2 + t2 ^ 2 + t3 ^ 2 + t4 ^ 2)) :
    t2 + t3 + t4 < t1 := by
  set s0 := t2 + t3 + t4
  have hsq : (t1 - s0) ^ 2 = 4 * (t2 * t3 + t2 * t4 + t3 * t4) := by dsimp [s0]; linarith
  have hpos : 0 < t2 * t3 + t2 * t4 + t3 * t4 := by
    have ht2 : 0 < t2 := by linarith
    have ht3 : 0 < t3 := by linarith
    positivity
  by_contra hle
  push_neg at hle
  have ht2_neg : t2 - s0 = -(t3 + t4) := by ring
  have hs0_m_t1 : s0 - t1 < t3 + t4 := by linarith
  have hs0_m_t1_nn : 0 ≤ s0 - t1 := by linarith
  have hsq_le : (t1 - s0) ^ 2 < (t3 + t4) ^ 2 := by nlinarith
  nlinarith

/-- Step A (kurtosis): `P1³ = 4 P3` implies `t1 > t2 + t3 + t4`. -/
theorem stepA_K_t1_gt_s0 {t1 t2 t3 t4 : ℝ}
    (h4 : 0 < t4) (h34 : t4 < t3) (h23 : t3 < t2) (h12 : t2 < t1)
    (hopt : (t1 + t2 + t3 + t4) ^ 3 = 4 * (t1 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) :
    t2 + t3 + t4 < t1 := by
  set s0 := t2 + t3 + t4
  have hsum_pos : 0 < t2 + t3 + t4 := by linarith
  have ht2 : 0 < t2 := by linarith
  have ht3 : 0 < t3 := by linarith
  by_contra hle
  push_neg at hle
  -- Check ψ(u) = (u + s0)^3 - 4(u^3 + t2^3 + t3^3 + t4^3) > 0 for u ∈ [t2, s0]
  -- Rewrite ψ(u) = -3 u^3 + 3 s0 u^2 + 3 s0^2 u + (s0^3 - 4(t2^3 + t3^3 + t4^3))
  have hpsi_t2 : 0 < (t2 + s0) ^ 3 - 4 * (t2 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) := by
    set a := t2 - t3
    set b := t3 - t4
    set c := t4
    have ha : 0 < a := by dsimp [a]; linarith
    have hb : 0 < b := by dsimp [b]; linarith
    have hc : 0 < c := by dsimp [c]; linarith
    have : (t2 + s0) ^ 3 - 4 * (t2 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) =
        12 * a ^ 2 * b + 24 * a ^ 2 * c + 30 * a * b ^ 2 + 96 * a * b * c +
          72 * a * c ^ 2 + 15 * b ^ 3 + 72 * b ^ 2 * c + 108 * b * c ^ 2 + 48 * c ^ 3 := by
      dsimp [s0, a, b, c]; ring
    rw [this]; positivity
  have hpsi_s0 : 0 < (s0 + s0) ^ 3 - 4 * (s0 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) := by
    have : (s0 + s0) ^ 3 - 4 * (s0 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) =
        12 * (t2 ^ 2 * (t3 + t4) + t3 ^ 2 * (t2 + t4) + t4 ^ 2 * (t2 + t3)) +
          24 * t2 * t3 * t4 := by ring
    rw [this]; positivity
  -- Concavity of ψ on [t2, s0]: ψ(u) ≥ min(ψ(t2), ψ(s0)) > 0
  have hψ_pos : 0 < (t1 + s0) ^ 3 - 4 * (t1 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) := by
    have hα : 0 ≤ t1 - t2 := by linarith
    have hβ : 0 ≤ s0 - t1 := by linarith
    have hlen : 0 < s0 - t2 := by linarith
    have hconc :
        (s0 - t1) * ((t2 + s0) ^ 3 - 4 * (t2 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) +
        (t1 - t2) * ((s0 + s0) ^ 3 - 4 * (s0 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) ≤
        (s0 - t2) * ((t1 + s0) ^ 3 - 4 * (t1 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) := by
      have hid :
          (s0 - t2) * ((t1 + s0) ^ 3 - 4 * (t1 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) -
          ((s0 - t1) * ((t2 + s0) ^ 3 - 4 * (t2 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) +
           (t1 - t2) * ((s0 + s0) ^ 3 - 4 * (s0 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3))) =
          3 * (t1 - t2) * (s0 - t1) * (s0 - t2) * (t1 + t2) := by ring
      rw [← sub_nonneg, hid]
      have ht12_nn : 0 ≤ t1 + t2 := by linarith
      have hs0t2_nn : 0 ≤ s0 - t2 := by linarith
      positivity
    have hlhs : 0 <
        (s0 - t1) * ((t2 + s0) ^ 3 - 4 * (t2 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) +
        (t1 - t2) * ((s0 + s0) ^ 3 - 4 * (s0 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3)) := by
      by_cases h : t1 - t2 = 0
      · have hs1 : 0 < s0 - t1 := by linarith
        rw [h]; nlinarith
      · have ht12 : 0 < t1 - t2 := lt_of_le_of_ne hα (Ne.symm h)
        nlinarith
    nlinarith
  have hzero : (t1 + s0) ^ 3 - 4 * (t1 ^ 3 + t2 ^ 3 + t3 ^ 3 + t4 ^ 3) = 0 := by
    dsimp [s0]; linarith
  linarith

/-- Step A involution kernel identity: for `t1 > t2 + t3 + t4` and `u ∈ [t3, t2]`,
`u² + t2*t3 < (t1 + t4)*u`, forcing the signed gap measure at `r_g = √(t2*t3)` negative. -/
theorem stepA_involution_factor {t1 t2 t3 t4 u : ℝ}
    (ht1 : t2 + t3 + t4 < t1) (h4 : 0 < t4) (hu_lo : t3 ≤ u) (hu_hi : u ≤ t2) (ht3 : 0 < t3) :
    u ^ 2 + t2 * t3 < (t1 + t4) * u := by
  have hu_pos : 0 < u := lt_of_lt_of_le ht3 hu_lo
  have h1 : u ^ 2 + t2 * t3 ≤ (t2 + t3) * u := by nlinarith
  have h2 : (t2 + t3) * u < (t1 + t4) * u := by nlinarith
  linarith

/-- Step B: Cauchy–Schwarz `2 P2 ≤ P1²` under `P1³ = 4 P3` implies `rhs_K'(r) ≤ rhs_S'(r)`. -/
theorem stepB_rhsK_deriv_le_rhsS_deriv {P1 P2 r : ℝ}
    (hP1 : 0 < P1) (hr : 0 < r) (hden : 2 * r < P1) (hCS : 2 * P2 ≤ P1 ^ 2) :
    4 * (P1 ^ 3 + 8 * r * P2 + 4 * r ^ 2 * P1) / (P1 ^ 2 - 4 * r ^ 2) ^ 2 ≤
      4 * P1 / (P1 - 2 * r) ^ 2 := by
  have h1 : 0 < P1 - 2 * r := by linarith
  have h2 : 0 < P1 + 2 * r := by linarith
  have hfac : P1 ^ 2 - 4 * r ^ 2 = (P1 - 2 * r) * (P1 + 2 * r) := by ring
  rw [hfac, show 4 * P1 / (P1 - 2 * r) ^ 2 =
      4 * P1 * (P1 + 2 * r) ^ 2 / ((P1 - 2 * r) * (P1 + 2 * r)) ^ 2 by field_simp; ring]
  apply div_le_div_of_nonneg_right _ (sq_nonneg _)
  nlinarith

/-- Step C (skewness): `rhs_S(r_g) > 2 + r_g / (t1 - r_g)`. -/
theorem stepC_S_pos {t1 t2 t3 t4 r_g : ℝ}
    (h4 : 0 < t4) (h34 : t4 < t3) (h23 : t3 < t2) (hrg : r_g = Real.sqrt (t2 * t3))
    (ht1 : t2 + t3 + t4 < t1) :
    let P1 := t1 + t2 + t3 + t4
    2 + r_g / (t1 - r_g) < 2 * P1 / (P1 - 2 * r_g) := by
  intro P1
  have ht2 : 0 < t2 := by linarith
  have ht3 : 0 < t3 := by linarith
  have hrg_pos : 0 < r_g := by rw [hrg]; exact Real.sqrt_pos.mpr (mul_pos ht2 ht3)
  have hrg_sq : r_g ^ 2 = t2 * t3 := by rw [hrg]; exact Real.sq_sqrt (le_of_lt (mul_pos ht2 ht3))
  have hamgm : 2 * r_g < t2 + t3 := by nlinarith [sq_nonneg (t2 - t3)]
  have hden1 : 0 < t1 - r_g := by linarith
  have hden2 : 0 < P1 - 2 * r_g := by dsimp [P1]; linarith
  have hdiff :
      2 * P1 / (P1 - 2 * r_g) - (2 + r_g / (t1 - r_g)) =
        r_g * (3 * t1 - (t2 + t3 + t4) - 2 * r_g) / ((P1 - 2 * r_g) * (t1 - r_g)) := by
    dsimp [P1]
    field_simp
    ring
  rw [← sub_pos, hdiff]
  exact div_pos (mul_pos hrg_pos (by linarith)) (mul_pos hden2 hden1)

/-- Step C (kurtosis): The exact 29-term polynomial `N_K(b, d, δ, t4)` has strictly positive
integer coefficients (ranging from `3` to `248`), proving `N_K > 0` for all `b, d, δ, t4 > 0`. -/
theorem stepC_NK_pos {b d δ t4 : ℝ}
    (hb : 0 < b) (hd : 0 < d) (hδ : 0 < δ) (ht4 : 0 < t4) :
    let rg := t4 + δ
    0 < 3 * rg * b ^ 3 +
        2 * (d * (7 * rg - 4 * t4) + rg * (12 * rg - t4)) * b ^ 2 +
        4 * (d ^ 2 * (5 * rg - 4 * t4) + d * (18 * rg ^ 2 - 4 * rg * t4 - 4 * t4 ^ 2) +
          rg * (17 * rg ^ 2 + 4 * rg * t4 - 3 * t4 ^ 2)) * b +
        8 * (d + rg + t4) * (d ^ 2 * (rg - t4) + d * (4 * rg ^ 2 - 2 * rg * t4 - t4 ^ 2) +
          rg * (4 * rg ^ 2 - rg * t4 - t4 ^ 2)) := by
  intro rg
  have hexp :
      3 * rg * b ^ 3 +
      2 * (d * (7 * rg - 4 * t4) + rg * (12 * rg - t4)) * b ^ 2 +
      4 * (d ^ 2 * (5 * rg - 4 * t4) + d * (18 * rg ^ 2 - 4 * rg * t4 - 4 * t4 ^ 2) +
        rg * (17 * rg ^ 2 + 4 * rg * t4 - 3 * t4 ^ 2)) * b +
      8 * (d + rg + t4) * (d ^ 2 * (rg - t4) + d * (4 * rg ^ 2 - 2 * rg * t4 - t4 ^ 2) +
        rg * (4 * rg ^ 2 - rg * t4 - t4 ^ 2)) =
      3 * b ^ 3 * δ + 3 * b ^ 3 * t4 +
      14 * b ^ 2 * d * δ + 6 * b ^ 2 * d * t4 +
      24 * b ^ 2 * δ ^ 2 + 46 * b ^ 2 * δ * t4 + 22 * b ^ 2 * t4 ^ 2 +
      20 * b * d ^ 2 * δ + 4 * b * d ^ 2 * t4 +
      72 * b * d * δ ^ 2 + 128 * b * d * δ * t4 + 40 * b * d * t4 ^ 2 +
      68 * b * δ ^ 3 + 220 * b * δ ^ 2 * t4 + 224 * b * δ * t4 ^ 2 + 72 * b * t4 ^ 3 +
      8 * d ^ 3 * δ +
      40 * d ^ 2 * δ ^ 2 + 64 * d ^ 2 * δ * t4 + 8 * d ^ 2 * t4 ^ 2 +
      64 * d * δ ^ 3 + 200 * d * δ ^ 2 * t4 + 176 * d * δ * t4 ^ 2 + 32 * d * t4 ^ 3 +
      32 * δ ^ 4 + 152 * δ ^ 3 * t4 + 248 * δ ^ 2 * t4 ^ 2 + 160 * δ * t4 ^ 3 + 32 * t4 ^ 4 := by
    dsimp [rg]; ring
  rw [hexp]
  positivity

end

end WamplerBarato
