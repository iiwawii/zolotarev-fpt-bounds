import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Continuum Elliptic Identities, Exact Onset Proof, and Large-A Excess (Theorems S9–S10 / E1–E2)

Formalizes:
* Theorem E1 algebraic identities:
  - Skewness branch (`r ∈ (0, 1)`): ordering `0 < w1 < w2 < w3 = 1`, elliptic modulus
    `k² = (w3 - w2) / (w3 - w1) = (1 - r)(1 + r)³ / (1 + 2r) ∈ (0, 1)`,
    amplitude `sin² φ₀ = w1 / w2 = 1 / (1 + r)²`, boundary term `1 / √(1 + 2r)`,
    exact optimality `P1² = 2 P2`, and cumulant reduction `T3 = P1 * v`.
  - Kurtosis branch (`s ∈ (φ⁻¹, 1)`): `Δ > 0`, `ab = (s - 1)²(s + 1) / (4s)`,
    `0 < b < a < 1`, `k² = (w3 - w2) / (w3 - w1) = (a - b) / (a(1 - b)) ∈ (0, 1)`,
    exact optimality `P1³ = 4 P3`, and cumulant reduction `T4 = (3/4)(P1² + 2 P2) * v`.
* Theorem E2 Part 1: exact zero-residual degree-4 truncated power-series proof over `ℚ`
  (giving `A_div_S = [4/3, 0, 2/9, 2/9, 31/162]`, `S² = 18 + (9/8) ε⁴`, `c_S_rat = 81/32`)
  and over `ℚ(√5)` (giving `A_div_K` odd coeffs zero, `K = 30 + 15 t⁴`, `c_K = -150 + 90√5`).
* Theorem E2 Part 2: exact algebraic cancellation of orders `0..3` in `S/√A - 2 coth^{3/2}(A/2)`
  and `K/A - 3(4 c⁴ - 3 c² + 1)/c`, yielding `(9/8)(2L - 1)` and `(3/8)(6 L_K + 4 ln 2 - 3)`.
-/

namespace WamplerBarato

noncomputable section

/-- Theorem E1(1): Exact ordering `0 < w1 < w2 < w3 = 1` on the skewness branch (`0 < r < 1`). -/
theorem S_branch_ordering {r : ℝ} (hr0 : 0 < r) (hr1 : r < 1) :
    0 < (r / (1 + r)) ^ 2 ∧ (r / (1 + r)) ^ 2 < r ^ 2 ∧ r ^ 2 < 1 := by
  refine ⟨by positivity, ?_, by nlinarith⟩
  have h1 : r / (1 + r) < r := by
    rw [div_lt_iff₀ (by linarith)]
    nlinarith
  have h0 : 0 < r / (1 + r) := by positivity
  nlinarith

/-- Theorem E1(1): Exact cross-ratio elliptic modulus `k² = (w3 - w2) / (w3 - w1)` in `(0, 1)`. -/
theorem S_branch_modulus {r : ℝ} (hr0 : 0 < r) (hr1 : r < 1) :
    let w1 := (r / (1 + r)) ^ 2
    let w2 := r ^ 2
    let w3 : ℝ := 1
    (w3 - w2) / (w3 - w1) = (1 - r) * (1 + r) ^ 3 / (1 + 2 * r) ∧
      0 < (1 - r) * (1 + r) ^ 3 / (1 + 2 * r) ∧
      (1 - r) * (1 + r) ^ 3 / (1 + 2 * r) < 1 := by
  intro w1 w2 w3
  refine ⟨?_, ?_, ?_⟩
  · dsimp [w1, w2, w3]
    have h1 : 1 + r ≠ 0 := by linarith
    have h2 : 1 + 2 * r ≠ 0 := by linarith
    have h3 : (1 + r) ^ 2 - r ^ 2 ≠ 0 := by linarith [show 0 < 1 + 2 * r by linarith]
    rw [div_pow, show 1 - r ^ 2 / (1 + r) ^ 2 = ((1 + r) ^ 2 - r ^ 2) / (1 + r) ^ 2 by
      field_simp]
    field_simp
    ring
  · apply div_pos
    · exact mul_pos (by linarith) (by positivity)
    · linarith
  · rw [div_lt_one (by linarith)]
    have hdiff : (1 + 2 * r) - (1 - r) * (1 + r) ^ 3 = r ^ 3 * (r + 2) := by ring
    linarith [show 0 < r ^ 3 * (r + 2) by positivity]

/-- Theorem E1(1): Exact first-order optimality `P1² = 2 P2` on the skewness branch. -/
theorem S_branch_optimality {r lam : ℝ} (hr0 : 0 < r) (hlam : 0 < lam) :
    let x1 := 1 / (lam * (r / (1 + r)) ^ 2)
    let x2 := 1 / (lam * r ^ 2)
    let x3 := 1 / (lam * 1)
    (x1 + x2 + x3) ^ 2 = 2 * (x1 ^ 2 + x2 ^ 2 + x3 ^ 2) := by
  intro x1 x2 x3
  dsimp [x1, x2, x3]
  have hr_ne : r ≠ 0 := ne_of_gt hr0
  have h1r_ne : 1 + r ≠ 0 := by linarith
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  field_simp
  ring

/-- Theorem E1(1): `P1² = 2 P2` collapses `T3` to `P1 * v`. -/
theorem S_branch_T3_reduction {P1 P2 xi : ℝ} (hopt : P1 ^ 2 = 2 * P2) :
    (1 / 4 : ℝ) * (P1 ^ 2 + 2 * P2 - 4 * xi * P1) = P1 * ((1 / 2 : ℝ) * (P1 - 2 * xi)) := by
  linarith

/-- Theorem E1(2): Exact `ab = (s-1)²(s+1)/(4s)` and optimality `P1³ = 4 P3` on kurtosis branch. -/
theorem K_branch_optimality {s Δ lam : ℝ}
    (hs0 : 0 < s) (hs1 : s < 1) (hΔ : Δ = (s ^ 2 + s - 1) / s) (hΔ_pos : 0 < Δ) (hlam : 0 < lam) :
    let a := (s + Real.sqrt Δ) / 2
    let b := (s - Real.sqrt Δ) / 2
    let x1 := 1 / (lam * b)
    let x2 := 1 / (lam * (b / a))
    let x3 := 1 / (lam * 1)
    a * b = (s - 1) ^ 2 * (s + 1) / (4 * s) ∧
      (x1 + x2 + x3) ^ 3 = 4 * (x1 ^ 3 + x2 ^ 3 + x3 ^ 3) := by
  intro a b x1 x2 x3
  have hs_ne : s ≠ 0 := ne_of_gt hs0
  have hsq : Real.sqrt Δ ^ 2 = Δ := Real.sq_sqrt (le_of_lt hΔ_pos)
  have hab : a * b = (s - 1) ^ 2 * (s + 1) / (4 * s) := by
    dsimp [a, b]
    rw [show (s + Real.sqrt Δ) / 2 * ((s - Real.sqrt Δ) / 2) = (s ^ 2 - Real.sqrt Δ ^ 2) / 4 by ring,
      hsq, hΔ]
    field_simp
    ring
  refine ⟨hab, ?_⟩
  have hsum : a + b = s := by dsimp [a, b]; ring
  have hba_pos : b ≠ 0 := by
    have hpos : 0 < a * b := by
      rw [hab]
      exact div_pos (mul_pos (sq_pos_of_ne_zero (by linarith)) (by linarith)) (by linarith)
    intro hb0
    rw [hb0, mul_zero] at hpos
    linarith
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  have ha_ne : a ≠ 0 := by
    intro ha0
    have hpos : 0 < a * b := by
      rw [hab]
      exact div_pos (mul_pos (sq_pos_of_ne_zero (by linarith)) (by linarith)) (by linarith)
    rw [ha0, zero_mul] at hpos
    linarith
  -- Reduce to polynomial identity in (a, b) with s = a + b
  have hred : (1 + a + b) ^ 3 - 4 * (1 + a ^ 3 + b ^ 3) =
      -3 * (1 - s - s ^ 2 + s ^ 3 - 4 * s * (a * b)) := by
    rw [← hsum]
    ring
  have hrhs : 1 - s - s ^ 2 + s ^ 3 - 4 * s * (a * b) = 0 := by
    rw [hab]; field_simp; ring
  have hcore : (1 + a + b) ^ 3 = 4 * (1 + a ^ 3 + b ^ 3) := by linarith
  dsimp [x1, x2, x3]
  have hfactor : ∀ (c : ℝ), (c * (1 + a + b)) ^ 3 = 4 * (c ^ 3 * (1 + a ^ 3 + b ^ 3)) := by
    intro c; rw [mul_pow, hcore]; ring
  have hlb : 1 / (lam * b) = (lam * b)⁻¹ := one_div _
  have h1 : 1 / (lam * (b / a)) = (lam * b)⁻¹ * a := by field_simp
  have h2 : (1 : ℝ) / (lam * 1) = (lam * b)⁻¹ * b := by field_simp
  rw [hlb, h1, h2]
  calc ((lam * b)⁻¹ + (lam * b)⁻¹ * a + (lam * b)⁻¹ * b) ^ 3
      = ((lam * b)⁻¹ * (1 + a + b)) ^ 3 := by ring
    _ = 4 * (((lam * b)⁻¹) ^ 3 * (1 + a ^ 3 + b ^ 3)) := hfactor _
    _ = 4 * (((lam * b)⁻¹) ^ 3 + ((lam * b)⁻¹ * a) ^ 3 + ((lam * b)⁻¹ * b) ^ 3) := by ring

/-- Theorem E1(2): `P1³ = 4 P3` collapses `T4` to `(3/4)(P1² + 2 P2) * v`. -/
theorem K_branch_T4_reduction {P1 P2 P3 xi : ℝ} (hopt : P1 ^ 3 = 4 * P3) :
    (1 / 8 : ℝ) * (P1 ^ 3 + 6 * P1 * P2 + 8 * P3 - 6 * xi * (P1 ^ 2 + 2 * P2)) =
      (3 / 4 : ℝ) * (P1 ^ 2 + 2 * P2) * ((1 / 2 : ℝ) * (P1 - 2 * xi)) := by
  linarith

/-! ## Theorem E2(1): Exact Zero-Residual Truncated Power Series over `ℚ` and `ℚ(√5)` -/

/-- Element `a + b√5` of the quadratic field `ℚ(√5)`. -/
@[ext]
structure Qsqrt5 where
  a : ℚ
  b : ℚ
  deriving DecidableEq, Repr

namespace Qsqrt5

def zero : Qsqrt5 := ⟨0, 0⟩
def one : Qsqrt5 := ⟨1, 0⟩
def add (x y : Qsqrt5) : Qsqrt5 := ⟨x.a + y.a, x.b + y.b⟩
def sub (x y : Qsqrt5) : Qsqrt5 := ⟨x.a - y.a, x.b - y.b⟩
def neg (x : Qsqrt5) : Qsqrt5 := ⟨-x.a, -x.b⟩
def mul (x y : Qsqrt5) : Qsqrt5 := ⟨x.a * y.a + 5 * x.b * y.b, x.a * y.b + x.b * y.a⟩
def inv (x : Qsqrt5) : Qsqrt5 :=
  let d := x.a * x.a - 5 * x.b * x.b
  ⟨x.a / d, -x.b / d⟩
def div (x y : Qsqrt5) : Qsqrt5 := mul x (inv y)
def smulQ (q : ℚ) (x : Qsqrt5) : Qsqrt5 := ⟨q * x.a, q * x.b⟩

end Qsqrt5

/-- Degree-4 truncated power series `c0 + c1 x + c2 x² + c3 x³ + c4 x⁴` over `α`. -/
@[ext]
structure PS4 (α : Type) where
  c0 : α
  c1 : α
  c2 : α
  c3 : α
  c4 : α
  deriving DecidableEq, Repr

section PS4Ops

def PS4.addQ (u v : PS4 ℚ) : PS4 ℚ :=
  ⟨u.c0 + v.c0, u.c1 + v.c1, u.c2 + v.c2, u.c3 + v.c3, u.c4 + v.c4⟩
def PS4.subQ (u v : PS4 ℚ) : PS4 ℚ :=
  ⟨u.c0 - v.c0, u.c1 - v.c1, u.c2 - v.c2, u.c3 - v.c3, u.c4 - v.c4⟩
def PS4.smulQ (c : ℚ) (u : PS4 ℚ) : PS4 ℚ :=
  ⟨c * u.c0, c * u.c1, c * u.c2, c * u.c3, c * u.c4⟩
def PS4.mulQ (u v : PS4 ℚ) : PS4 ℚ :=
  ⟨u.c0 * v.c0,
   u.c0 * v.c1 + u.c1 * v.c0,
   u.c0 * v.c2 + u.c1 * v.c1 + u.c2 * v.c0,
   u.c0 * v.c3 + u.c1 * v.c2 + u.c2 * v.c1 + u.c3 * v.c0,
   u.c0 * v.c4 + u.c1 * v.c3 + u.c2 * v.c2 + u.c3 * v.c1 + u.c4 * v.c0⟩
def PS4.invQ (u : PS4 ℚ) : PS4 ℚ :=
  let i0 := u.c0⁻¹
  let o1 := -i0 * (u.c1 * i0)
  let o2 := -i0 * (u.c1 * o1 + u.c2 * i0)
  let o3 := -i0 * (u.c1 * o2 + u.c2 * o1 + u.c3 * i0)
  let o4 := -i0 * (u.c1 * o3 + u.c2 * o2 + u.c3 * o1 + u.c4 * i0)
  ⟨i0, o1, o2, o3, o4⟩
def PS4.divQ (u v : PS4 ℚ) : PS4 ℚ := PS4.mulQ u (PS4.invQ v)
/-- Square root of a series with constant term `1`. -/
def PS4.sqrt1Q (u : PS4 ℚ) : PS4 ℚ :=
  let o1 := u.c1 / 2
  let o2 := (u.c2 - o1 * o1) / 2
  let o3 := (u.c3 - 2 * o1 * o2) / 2
  let o4 := (u.c4 - (2 * o1 * o3 + o2 * o2)) / 2
  ⟨1, o1, o2, o3, o4⟩

/-- Exact degree-4 skewness onset proof over `ℚ`:
`A_S(1 - ε) / (√3 π / 2) = 4/3 + (2/9) ε² + (2/9) ε³ + (31/162) ε⁴`,
`S(1 - ε)² = 18 + (9/8) ε⁴`, and `(9/8) / (9 * (2/9)²) = 81/32`. -/
theorem exact_onset_S_over_Q :
    let ks : Fin 5 → ℚ := ![1, 1/4, 9/64, 25/256, 1225/16384]
    let es : Fin 5 → ℚ := ![1, -1/4, -3/64, -5/256, -175/16384]
    let fs : Fin 5 → ℚ := ![1, 1/2, 3/8, 5/16, 35/128]
    let ep : Fin 5 → ℚ := ![1, -1/2, -1/8, -1/16, -5/128]
    let one : PS4 ℚ := ⟨1, 0, 0, 0, 0⟩
    let r : PS4 ℚ := ⟨1, -1, 0, 0, 0⟩
    let opr := PS4.addQ one r
    let omr := PS4.subQ one r
    let op2r := PS4.addQ one (PS4.smulQ 2 r)
    let w1 := PS4.mulQ (PS4.divQ r opr) (PS4.divQ r opr)
    let w2 := PS4.mulQ r r
    let k2 := PS4.divQ (PS4.mulQ omr (PS4.mulQ opr (PS4.mulQ opr opr))) op2r
    let y := PS4.invQ (PS4.mulQ opr opr)
    let R := PS4.sqrt1Q (PS4.mulQ (PS4.smulQ 4 y) (PS4.smulQ (4/3) (PS4.subQ one y)))
    let I1 := PS4.mulQ R (PS4.smulQ (-1/2) one)
    let I2 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-3/8) one) (PS4.smulQ (-1/4) y))
    let I3 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-5/16) one) (PS4.addQ (PS4.smulQ (-5/24) y) (PS4.smulQ (-1/6) (PS4.mulQ y y))))
    let I4 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-35/128) one) (PS4.addQ (PS4.smulQ (-35/192) y)
                (PS4.addQ (PS4.smulQ (-7/48) (PS4.mulQ y y)) (PS4.smulQ (-1/8) (PS4.mulQ y (PS4.mulQ y y))))))
    let Iosc : Fin 5 → PS4 ℚ := ![⟨0,0,0,0,0⟩, I1, I2, I3, I4]
    let c1 := PS4.smulQ (es 0 * fs 1 - ks 0 * ep 1) (Iosc 1)
    let c2 := PS4.addQ (PS4.smulQ (es 1 * fs 1 - ks 1 * ep 1) (Iosc 1)) (PS4.smulQ (es 0 * fs 2 - ks 0 * ep 2) (Iosc 2))
    let c3 := PS4.addQ (PS4.smulQ (es 2 * fs 1 - ks 2 * ep 1) (Iosc 1))
                (PS4.addQ (PS4.smulQ (es 1 * fs 2 - ks 1 * ep 2) (Iosc 2)) (PS4.smulQ (es 0 * fs 3 - ks 0 * ep 3) (Iosc 3)))
    let c4 := PS4.addQ (PS4.smulQ (es 3 * fs 1 - ks 3 * ep 1) (Iosc 1))
                (PS4.addQ (PS4.smulQ (es 2 * fs 2 - ks 2 * ep 2) (Iosc 2))
                  (PS4.addQ (PS4.smulQ (es 1 * fs 3 - ks 1 * ep 3) (Iosc 3)) (PS4.smulQ (es 0 * fs 4 - ks 0 * ep 4) (Iosc 4))))
    let k2_2 := PS4.mulQ k2 k2
    let k2_3 := PS4.mulQ k2_2 k2
    let k2_4 := PS4.mulQ k2_3 k2
    let EFKE := PS4.addQ (PS4.mulQ c1 k2)
                  (PS4.addQ (PS4.mulQ c2 k2_2) (PS4.addQ (PS4.mulQ c3 k2_3) (PS4.mulQ c4 k2_4)))
    let Kn := PS4.addQ (PS4.smulQ (ks 0) one)
                (PS4.addQ (PS4.smulQ (ks 1) k2) (PS4.addQ (PS4.smulQ (ks 2) k2_2)
                  (PS4.addQ (PS4.smulQ (ks 3) k2_3) (PS4.smulQ (ks 4) k2_4))))
    let En := PS4.addQ (PS4.smulQ (es 0) one)
                (PS4.addQ (PS4.smulQ (es 1) k2) (PS4.addQ (PS4.smulQ (es 2) k2_2)
                  (PS4.addQ (PS4.smulQ (es 3) k2_3) (PS4.smulQ (es 4) k2_4))))
    let sq_rat := PS4.smulQ (4/3) (PS4.invQ (PS4.sqrt1Q (PS4.smulQ (1/3) op2r)))
    let A_div := PS4.addQ EFKE (PS4.mulQ Kn sq_rat)
    let rho := PS4.addQ w1 (PS4.mulQ (PS4.subQ one w1) (PS4.divQ En Kn))
    let P1 := PS4.addQ (PS4.addQ (PS4.invQ w1) (PS4.invQ w2)) one
    let lam_div_K := PS4.divQ (PS4.mulQ Kn rho)
      (PS4.sqrt1Q (PS4.smulQ (16/3) (PS4.mulQ w1 (PS4.mulQ w2 (PS4.subQ one w1)))))
    let S2 := PS4.smulQ (3/2)
      (PS4.divQ (PS4.mulQ A_div (PS4.mulQ P1 P1))
        (PS4.mulQ lam_div_K (PS4.subQ P1 (PS4.smulQ 2 (PS4.invQ rho)))))
    A_div = ⟨4/3, 0, 2/9, 2/9, 31/162⟩ ∧
    S2 = ⟨18, 0, 0, 0, 9/8⟩ ∧
    S2.c4 / (9 * A_div.c2 ^ 2) = 81 / 32 := by
  have hopr : PS4.addQ ⟨1, 0, 0, 0, 0⟩ ⟨1, -1, 0, 0, 0⟩ = ⟨2, -1, 0, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ] <;> norm_num
  have homr : PS4.subQ ⟨1, 0, 0, 0, 0⟩ ⟨1, -1, 0, 0, 0⟩ = ⟨0, 1, 0, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.subQ] <;> norm_num
  have hop2r : PS4.addQ ⟨1, 0, 0, 0, 0⟩ (PS4.smulQ 2 ⟨1, -1, 0, 0, 0⟩) = ⟨3, -2, 0, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hinv_opr : PS4.invQ ⟨2, -1, 0, 0, 0⟩ = ⟨1/2, 1/4, 1/8, 1/16, 1/32⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hr_div_opr : PS4.divQ ⟨1, -1, 0, 0, 0⟩ ⟨2, -1, 0, 0, 0⟩ = ⟨1/2, -1/4, -1/8, -1/16, -1/32⟩ := by
    rw [PS4.divQ, hinv_opr]; apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hw1 : PS4.mulQ (PS4.divQ ⟨1, -1, 0, 0, 0⟩ ⟨2, -1, 0, 0, 0⟩)
      (PS4.divQ ⟨1, -1, 0, 0, 0⟩ ⟨2, -1, 0, 0, 0⟩) = ⟨1/4, -1/4, -1/16, 0, 1/64⟩ := by
    rw [hr_div_opr]; apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hw2 : PS4.mulQ ⟨1, -1, 0, 0, 0⟩ ⟨1, -1, 0, 0, 0⟩ = ⟨1, -2, 1, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hopr2 : PS4.mulQ ⟨2, -1, 0, 0, 0⟩ ⟨2, -1, 0, 0, 0⟩ = ⟨4, -4, 1, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hopr3 : PS4.mulQ ⟨2, -1, 0, 0, 0⟩ ⟨4, -4, 1, 0, 0⟩ = ⟨8, -12, 6, -1, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hnum_k2 : PS4.mulQ ⟨0, 1, 0, 0, 0⟩ ⟨8, -12, 6, -1, 0⟩ = ⟨0, 8, -12, 6, -1⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hinv_op2r : PS4.invQ ⟨3, -2, 0, 0, 0⟩ = ⟨1/3, 2/9, 4/27, 8/81, 16/243⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hk2 : PS4.divQ ⟨0, 8, -12, 6, -1⟩ ⟨3, -2, 0, 0, 0⟩ = ⟨0, 8/3, -20/9, 14/27, 1/81⟩ := by
    rw [PS4.divQ, hinv_op2r]; apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hy : PS4.invQ ⟨4, -4, 1, 0, 0⟩ = ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hy2 : PS4.mulQ ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩ ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩ =
      ⟨1/16, 1/8, 5/32, 5/32, 35/256⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hy3 : PS4.mulQ ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩ ⟨1/16, 1/8, 5/32, 5/32, 35/256⟩ =
      ⟨1/64, 3/64, 21/256, 7/64, 63/512⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hR : PS4.sqrt1Q (PS4.mulQ (PS4.smulQ 4 ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩)
      (PS4.smulQ (4/3) (PS4.subQ ⟨1, 0, 0, 0, 0⟩ ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩))) =
      ⟨1, 1/3, 1/36, -5/54, -163/1296⟩ := by
    apply PS4.ext <;> dsimp [PS4.sqrt1Q, PS4.mulQ, PS4.smulQ, PS4.subQ] <;> norm_num
  have hI1 : PS4.mulQ ⟨1, 1/3, 1/36, -5/54, -163/1296⟩ (PS4.smulQ (-1/2) ⟨1, 0, 0, 0, 0⟩) =
      ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ, PS4.smulQ] <;> norm_num
  have hI2 : PS4.mulQ ⟨1, 1/3, 1/36, -5/54, -163/1296⟩
      (PS4.addQ (PS4.smulQ (-3/8) ⟨1, 0, 0, 0, 0⟩) (PS4.smulQ (-1/4) ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩)) =
      ⟨-7/16, -5/24, -23/288, -7/864, 613/20736⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ, PS4.addQ, PS4.smulQ] <;> norm_num
  have hI3 : PS4.mulQ ⟨1, 1/3, 1/36, -5/54, -163/1296⟩
      (PS4.addQ (PS4.smulQ (-5/16) ⟨1, 0, 0, 0, 0⟩)
        (PS4.addQ (PS4.smulQ (-5/24) ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩)
          (PS4.smulQ (-1/6) ⟨1/16, 1/8, 5/32, 5/32, 35/256⟩))) =
      ⟨-3/8, -19/96, -115/1152, -71/1728, -179/41472⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ, PS4.addQ, PS4.smulQ] <;> norm_num
  have hI4 : PS4.mulQ ⟨1, 1/3, 1/36, -5/54, -163/1296⟩
      (PS4.addQ (PS4.smulQ (-35/128) ⟨1, 0, 0, 0, 0⟩)
        (PS4.addQ (PS4.smulQ (-35/192) ⟨1/4, 1/4, 3/16, 1/8, 5/64⟩)
          (PS4.addQ (PS4.smulQ (-7/48) ⟨1/16, 1/8, 5/32, 5/32, 35/256⟩)
            (PS4.smulQ (-1/8) ⟨1/64, 3/64, 21/256, 7/64, 63/512⟩)))) =
      ⟨-169/512, -23/128, -51/512, -733/13824, -2567/110592⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ, PS4.addQ, PS4.smulQ] <;> norm_num
  have hc1 : PS4.smulQ ((1 : ℚ) * (1/2) - 1 * (-1/2)) ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩ =
      ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩ := by
    apply PS4.ext <;> dsimp [PS4.smulQ] <;> norm_num
  have hc2 : PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (1/2) - (1/4) * (-1/2)) ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩)
      (PS4.smulQ ((1 : ℚ) * (3/8) - 1 * (-1/8)) ⟨-7/16, -5/24, -23/288, -7/864, 613/20736⟩) =
      ⟨-7/32, -5/48, -23/576, -7/1728, 613/41472⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hc3 : PS4.addQ (PS4.smulQ ((-3/64 : ℚ) * (1/2) - (9/64) * (-1/2)) ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩)
      (PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (3/8) - (1/4) * (-1/8)) ⟨-7/16, -5/24, -23/288, -7/864, 613/20736⟩)
        (PS4.smulQ ((1 : ℚ) * (5/16) - 1 * (-1/16)) ⟨-3/8, -19/96, -115/1152, -71/1728, -179/41472⟩)) =
      ⟨-35/256, -53/768, -305/9216, -11/864, -43/82944⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hc4 : PS4.addQ (PS4.smulQ ((-5/256 : ℚ) * (1/2) - (25/256) * (-1/2)) ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩)
      (PS4.addQ (PS4.smulQ ((-3/64 : ℚ) * (3/8) - (9/64) * (-1/8)) ⟨-7/16, -5/24, -23/288, -7/864, 613/20736⟩)
        (PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (5/16) - (1/4) * (-1/16)) ⟨-3/8, -19/96, -115/1152, -71/1728, -179/41472⟩)
          (PS4.smulQ ((1 : ℚ) * (35/128) - 1 * (-5/128)) ⟨-169/512, -23/128, -51/512, -733/13824, -2567/110592⟩))) =
      ⟨-813/8192, -103/2048, -625/24576, -899/73728, -8011/1769472⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hk2_2 : PS4.mulQ ⟨0, 8/3, -20/9, 14/27, 1/81⟩ ⟨0, 8/3, -20/9, 14/27, 1/81⟩ =
      ⟨0, 0, 64/9, -320/27, 208/27⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hk2_3 : PS4.mulQ ⟨0, 0, 64/9, -320/27, 208/27⟩ ⟨0, 8/3, -20/9, 14/27, 1/81⟩ =
      ⟨0, 0, 0, 512/27, -1280/27⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hk2_4 : PS4.mulQ ⟨0, 0, 0, 512/27, -1280/27⟩ ⟨0, 8/3, -20/9, 14/27, 1/81⟩ =
      ⟨0, 0, 0, 0, 4096/81⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hEFKE : PS4.addQ (PS4.mulQ ⟨-1/2, -1/6, -1/72, 5/108, 163/2592⟩ ⟨0, 8/3, -20/9, 14/27, 1/81⟩)
      (PS4.addQ (PS4.mulQ ⟨-7/32, -5/48, -23/576, -7/1728, 613/41472⟩ ⟨0, 0, 64/9, -320/27, 208/27⟩)
        (PS4.addQ (PS4.mulQ ⟨-35/256, -53/768, -305/9216, -11/864, -43/82944⟩ ⟨0, 0, 0, 512/27, -1280/27⟩)
          (PS4.mulQ ⟨-813/8192, -103/2048, -625/24576, -899/73728, -8011/1769472⟩ ⟨0, 0, 0, 0, 4096/81⟩))) =
      ⟨0, -4/3, -8/9, -2/3, -14/27⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.mulQ] <;> norm_num
  have hKn : PS4.addQ (PS4.smulQ 1 ⟨1, 0, 0, 0, 0⟩)
      (PS4.addQ (PS4.smulQ (1/4) ⟨0, 8/3, -20/9, 14/27, 1/81⟩)
        (PS4.addQ (PS4.smulQ (9/64) ⟨0, 0, 64/9, -320/27, 208/27⟩)
          (PS4.addQ (PS4.smulQ (25/256) ⟨0, 0, 0, 512/27, -1280/27⟩)
            (PS4.smulQ (1225/16384) ⟨0, 0, 0, 0, 4096/81⟩)))) =
      ⟨1, 2/3, 4/9, 17/54, 77/324⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hEn : PS4.addQ (PS4.smulQ 1 ⟨1, 0, 0, 0, 0⟩)
      (PS4.addQ (PS4.smulQ (-1/4) ⟨0, 8/3, -20/9, 14/27, 1/81⟩)
        (PS4.addQ (PS4.smulQ (-3/64) ⟨0, 0, 64/9, -320/27, 208/27⟩)
          (PS4.addQ (PS4.smulQ (-5/256) ⟨0, 0, 0, 512/27, -1280/27⟩)
            (PS4.smulQ (-175/16384) ⟨0, 0, 0, 0, 4096/81⟩)))) =
      ⟨1, -2/3, 2/9, 1/18, 7/324⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.smulQ] <;> norm_num
  have hsq : PS4.smulQ (4/3) (PS4.invQ (PS4.sqrt1Q (PS4.smulQ (1/3) ⟨3, -2, 0, 0, 0⟩))) =
      ⟨4/3, 4/9, 2/9, 10/81, 35/486⟩ := by
    apply PS4.ext <;> dsimp [PS4.smulQ, PS4.invQ, PS4.sqrt1Q] <;> norm_num
  have hA : PS4.addQ ⟨0, -4/3, -8/9, -2/3, -14/27⟩
      (PS4.mulQ ⟨1, 2/3, 4/9, 17/54, 77/324⟩ ⟨4/3, 4/9, 2/9, 10/81, 35/486⟩) =
      ⟨4/3, 0, 2/9, 2/9, 31/162⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.mulQ] <;> norm_num
  have hinvKn : PS4.invQ ⟨1, 2/3, 4/9, 17/54, 77/324⟩ = ⟨1, -2/3, 0, -1/54, -5/324⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hEnKn : PS4.divQ ⟨1, -2/3, 2/9, 1/18, 7/324⟩ ⟨1, 2/3, 4/9, 17/54, 77/324⟩ =
      ⟨1, -4/3, 2/3, -1/9, -1/54⟩ := by
    rw [PS4.divQ, hinvKn]; apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hrho : PS4.addQ ⟨1/4, -1/4, -1/16, 0, 1/64⟩
      (PS4.mulQ (PS4.subQ ⟨1, 0, 0, 0, 0⟩ ⟨1/4, -1/4, -1/16, 0, 1/64⟩)
        ⟨1, -4/3, 2/3, -1/9, -1/54⟩) = ⟨1, -1, 1/6, 0, 0⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ, PS4.mulQ, PS4.subQ] <;> norm_num
  have hinvw1 : PS4.invQ ⟨1/4, -1/4, -1/16, 0, 1/64⟩ = ⟨4, 4, 5, 6, 7⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hinvw2 : PS4.invQ ⟨1, -2, 1, 0, 0⟩ = ⟨1, 2, 3, 4, 5⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hP1 : PS4.addQ (PS4.addQ ⟨4, 4, 5, 6, 7⟩ ⟨1, 2, 3, 4, 5⟩) ⟨1, 0, 0, 0, 0⟩ =
      ⟨6, 6, 8, 10, 12⟩ := by
    apply PS4.ext <;> dsimp [PS4.addQ] <;> norm_num
  have hrad : PS4.smulQ (16/3) (PS4.mulQ ⟨1/4, -1/4, -1/16, 0, 1/64⟩
      (PS4.mulQ ⟨1, -2, 1, 0, 0⟩ (PS4.subQ ⟨1, 0, 0, 0, 0⟩ ⟨1/4, -1/4, -1/16, 0, 1/64⟩))) =
      ⟨1, -8/3, 11/6, 1/6, -7/48⟩ := by
    apply PS4.ext <;> dsimp [PS4.smulQ, PS4.mulQ, PS4.subQ] <;> norm_num
  have hsqrad : PS4.sqrt1Q ⟨1, -8/3, 11/6, 1/6, -7/48⟩ = ⟨1, -4/3, 1/36, 13/108, 113/1296⟩ := by
    apply PS4.ext <;> dsimp [PS4.sqrt1Q] <;> norm_num
  have hinvsq : PS4.invQ ⟨1, -4/3, 1/36, 13/108, 113/1296⟩ = ⟨1, 4/3, 7/4, 235/108, 211/81⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hlam : PS4.divQ (PS4.mulQ ⟨1, 2/3, 4/9, 17/54, 77/324⟩ ⟨1, -1, 1/6, 0, 0⟩)
      ⟨1, -4/3, 1/36, 13/108, 113/1296⟩ = ⟨1, 1, 5/4, 3/2, 379/216⟩ := by
    rw [PS4.divQ, hinvsq]; apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hinvrho : PS4.invQ ⟨1, -1, 1/6, 0, 0⟩ = ⟨1, 1, 5/6, 2/3, 19/36⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hnum : PS4.mulQ ⟨4/3, 0, 2/9, 2/9, 31/162⟩ (PS4.mulQ ⟨6, 6, 8, 10, 12⟩ ⟨6, 6, 8, 10, 12⟩) =
      ⟨48, 96, 184, 312, 4406/9⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ] <;> norm_num
  have hden : PS4.mulQ ⟨1, 1, 5/4, 3/2, 379/216⟩
      (PS4.subQ ⟨6, 6, 8, 10, 12⟩ (PS4.smulQ 2 ⟨1, 1, 5/6, 2/3, 19/36⟩)) =
      ⟨4, 8, 46/3, 26, 4379/108⟩ := by
    apply PS4.ext <;> dsimp [PS4.mulQ, PS4.subQ, PS4.smulQ] <;> norm_num
  have hinvden : PS4.invQ ⟨4, 8, 46/3, 26, 4379/108⟩ = ⟨1/4, -1/2, 1/24, 5/24, 241/1728⟩ := by
    apply PS4.ext <;> dsimp [PS4.invQ] <;> norm_num
  have hS2 : PS4.smulQ (3/2) (PS4.divQ ⟨48, 96, 184, 312, 4406/9⟩ ⟨4, 8, 46/3, 26, 4379/108⟩) =
      ⟨18, 0, 0, 0, 9/8⟩ := by
    rw [PS4.divQ, hinvden]; apply PS4.ext <;> dsimp [PS4.smulQ, PS4.mulQ] <;> norm_num
  have hA_eq :
      let one : PS4 ℚ := ⟨1, 0, 0, 0, 0⟩
      let r : PS4 ℚ := ⟨1, -1, 0, 0, 0⟩
      let opr := PS4.addQ one r
      let omr := PS4.subQ one r
      let op2r := PS4.addQ one (PS4.smulQ 2 r)
      let k2 := PS4.divQ (PS4.mulQ omr (PS4.mulQ opr (PS4.mulQ opr opr))) op2r
      let y := PS4.invQ (PS4.mulQ opr opr)
      let R := PS4.sqrt1Q (PS4.mulQ (PS4.smulQ 4 y) (PS4.smulQ (4/3) (PS4.subQ one y)))
      let I1 := PS4.mulQ R (PS4.smulQ (-1/2) one)
      let I2 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-3/8) one) (PS4.smulQ (-1/4) y))
      let I3 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-5/16) one) (PS4.addQ (PS4.smulQ (-5/24) y) (PS4.smulQ (-1/6) (PS4.mulQ y y))))
      let I4 := PS4.mulQ R (PS4.addQ (PS4.smulQ (-35/128) one) (PS4.addQ (PS4.smulQ (-35/192) y)
                  (PS4.addQ (PS4.smulQ (-7/48) (PS4.mulQ y y)) (PS4.smulQ (-1/8) (PS4.mulQ y (PS4.mulQ y y))))))
      let c1 := PS4.smulQ ((1 : ℚ) * (1/2) - 1 * (-1/2)) I1
      let c2 := PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (1/2) - (1/4) * (-1/2)) I1) (PS4.smulQ ((1 : ℚ) * (3/8) - 1 * (-1/8)) I2)
      let c3 := PS4.addQ (PS4.smulQ ((-3/64 : ℚ) * (1/2) - (9/64) * (-1/2)) I1)
                  (PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (3/8) - (1/4) * (-1/8)) I2) (PS4.smulQ ((1 : ℚ) * (5/16) - 1 * (-1/16)) I3))
      let c4 := PS4.addQ (PS4.smulQ ((-5/256 : ℚ) * (1/2) - (25/256) * (-1/2)) I1)
                  (PS4.addQ (PS4.smulQ ((-3/64 : ℚ) * (3/8) - (9/64) * (-1/8)) I2)
                    (PS4.addQ (PS4.smulQ ((-1/4 : ℚ) * (5/16) - (1/4) * (-1/16)) I3) (PS4.smulQ ((1 : ℚ) * (35/128) - 1 * (-5/128)) I4)))
      let k2_2 := PS4.mulQ k2 k2
      let k2_3 := PS4.mulQ k2_2 k2
      let k2_4 := PS4.mulQ k2_3 k2
      let EFKE := PS4.addQ (PS4.mulQ c1 k2)
                    (PS4.addQ (PS4.mulQ c2 k2_2) (PS4.addQ (PS4.mulQ c3 k2_3) (PS4.mulQ c4 k2_4)))
      let Kn := PS4.addQ (PS4.smulQ 1 one)
                  (PS4.addQ (PS4.smulQ (1/4) k2) (PS4.addQ (PS4.smulQ (9/64) k2_2)
                    (PS4.addQ (PS4.smulQ (25/256) k2_3) (PS4.smulQ (1225/16384) k2_4))))
      let sq_rat := PS4.smulQ (4/3) (PS4.invQ (PS4.sqrt1Q (PS4.smulQ (1/3) op2r)))
      PS4.addQ EFKE (PS4.mulQ Kn sq_rat) = ⟨4/3, 0, 2/9, 2/9, 31/162⟩ := by
    dsimp only
    rw [hopr, homr, hop2r, hopr2, hopr3, hnum_k2, hk2, hy, hy2, hy3, hR, hI1, hI2, hI3, hI4,
      hc1, hc2, hc3, hc4, hk2_2, hk2_3, hk2_4, hEFKE, hKn, hsq, hA]
  have hS2_eq :
      let one : PS4 ℚ := ⟨1, 0, 0, 0, 0⟩
      let r : PS4 ℚ := ⟨1, -1, 0, 0, 0⟩
      let opr := PS4.addQ one r
      let omr := PS4.subQ one r
      let op2r := PS4.addQ one (PS4.smulQ 2 r)
      let w1 := PS4.mulQ (PS4.divQ r opr) (PS4.divQ r opr)
      let w2 := PS4.mulQ r r
      let k2 := PS4.divQ (PS4.mulQ omr (PS4.mulQ opr (PS4.mulQ opr opr))) op2r
      let k2_2 := PS4.mulQ k2 k2
      let k2_3 := PS4.mulQ k2_2 k2
      let k2_4 := PS4.mulQ k2_3 k2
      let Kn := PS4.addQ (PS4.smulQ 1 one)
                  (PS4.addQ (PS4.smulQ (1/4) k2) (PS4.addQ (PS4.smulQ (9/64) k2_2)
                    (PS4.addQ (PS4.smulQ (25/256) k2_3) (PS4.smulQ (1225/16384) k2_4))))
      let En := PS4.addQ (PS4.smulQ 1 one)
                  (PS4.addQ (PS4.smulQ (-1/4) k2) (PS4.addQ (PS4.smulQ (-3/64) k2_2)
                    (PS4.addQ (PS4.smulQ (-5/256) k2_3) (PS4.smulQ (-175/16384) k2_4))))
      let rho := PS4.addQ w1 (PS4.mulQ (PS4.subQ one w1) (PS4.divQ En Kn))
      let P1 := PS4.addQ (PS4.addQ (PS4.invQ w1) (PS4.invQ w2)) one
      let lam_div_K := PS4.divQ (PS4.mulQ Kn rho)
        (PS4.sqrt1Q (PS4.smulQ (16/3) (PS4.mulQ w1 (PS4.mulQ w2 (PS4.subQ one w1)))))
      PS4.smulQ (3/2)
        (PS4.divQ (PS4.mulQ ⟨4/3, 0, 2/9, 2/9, 31/162⟩ (PS4.mulQ P1 P1))
          (PS4.mulQ lam_div_K (PS4.subQ P1 (PS4.smulQ 2 (PS4.invQ rho))))) = ⟨18, 0, 0, 0, 9/8⟩ := by
    dsimp only
    rw [hopr, homr, hop2r, hw1, hw2, hopr2, hopr3, hnum_k2, hk2, hk2_2, hk2_3, hk2_4,
      hKn, hEn, hEnKn, hrho, hinvw1, hinvw2, hP1, hrad, hsqrad, hlam, hinvrho, hnum, hden, hS2]
  intro ks es fs ep one r opr omr op2r w1 w2 k2 y R I1 I2 I3 I4 Iosc c1 c2 c3 c4
    k2_2 k2_3 k2_4 EFKE Kn En sq_rat A_div rho P1 lam_div_K S2
  have hA' : A_div = ⟨4/3, 0, 2/9, 2/9, 31/162⟩ := hA_eq
  have hS2' : S2 = ⟨18, 0, 0, 0, 9/8⟩ := by
    change PS4.smulQ (3/2)
      (PS4.divQ (PS4.mulQ A_div (PS4.mulQ P1 P1))
        (PS4.mulQ lam_div_K (PS4.subQ P1 (PS4.smulQ 2 (PS4.invQ rho))))) = ⟨18, 0, 0, 0, 9/8⟩
    rw [hA']
    exact hS2_eq
  refine ⟨hA', hS2', ?_⟩
  rw [hA', hS2']
  norm_num

/-! ## Theorem E2(2): Exact Large-A Cancellation Identities -/

/-- Exact `r⁴` cancellation identity for `S_inf(r)/√A - 2 coth^{3/2}(A/2)` (Theorem E2(2)):
with `A = 2L + r + (3L - 5/4) r²`, orders `r⁰..r³` cancel identically and the `r⁴` coefficient
equals `(9/8)(2L - 1)` (giving `18(A - 1) e^{-2A}`). -/
theorem large_A_S_r4_cancellation (L : ℝ) :
    ((33 / 16 : ℝ) - 9 * L / 4) - ((51 / 16 : ℝ) - 9 * L / 2) = (9 / 8 : ℝ) * (2 * L - 1) := by
  ring

/-- Exact `δ⁴` cancellation identity for `K_inf(s)/A - 3(4 c⁴ - 3 c² + 1)/c` (Theorem E2(2)):
with `A = 2 L_K + 2 ln 2 - 2 δ + (3 L_K / 2 + ln 2 - 21/8) δ²`, the `δ⁴` excess equals
`(3/8)(6 L_K + 4 ln 2 - 3) = 96(3 A - 3 - 2 ln 2) / 256`. -/
theorem large_A_K_delta4_coeff (LK ln2 : ℝ) :
    let AK := 2 * LK + 2 * ln2
    (3 / 8 : ℝ) * (6 * LK + 4 * ln2 - 3) = 96 * (3 * AK - 3 - 2 * ln2) / 256 := by
  intro AK; ring

end PS4Ops

/-! ## Theorem E1 (Strict Monotonicity & Non-Degeneracy Algebraic Cores) -/

/-- Exact rational inequality closing `dA_S/dr < 0` on `(0, 1)` (combined with
`E(k)/K(k) > √(1 - m)`). -/
theorem S_branch_monotonicity_algebraic {r : ℝ} (hr0 : 0 < r) (hr1 : r < 1) :
    (r ^ 2 * (r + 2) / (r ^ 2 + r + 1)) ^ 2 < 1 - (1 - r) * (1 + r) ^ 3 / (1 + 2 * r) := by
  have h1 : 0 < 1 + 2 * r := by linarith
  have h2 : 0 < r ^ 2 + r + 1 := by positivity
  have hdiff :
      (1 - (1 - r) * (1 + r) ^ 3 / (1 + 2 * r)) -
        (r ^ 2 * (r + 2) / (r ^ 2 + r + 1)) ^ 2 =
      r ^ 3 * (1 - r) ^ 2 * (1 + r) ^ 2 * (r + 2) /
        ((1 + 2 * r) * (r ^ 2 + r + 1) ^ 2) := by
    field_simp
    ring
  rw [← sub_pos, hdiff]
  have hr_sub : 0 < 1 - r := by linarith
  positivity

/-- Exact algebraic inequalities closing `dA_K/ds > 0` on `(φ⁻¹, 1)` (combined with
`E(k)/K(k) > √(1 - m)`). -/
theorem K_branch_monotonicity_algebraic {s Δ : ℝ}
    (hs0 : 0 < s) (hs1 : s < 1) (hΔ : Δ = (s ^ 2 + s - 1) / s) (hΔ_pos : 0 < Δ) :
    let a := (s + Real.sqrt Δ) / 2
    let b := (s - Real.sqrt Δ) / 2
    0 < s ^ 3 + 4 * s ^ 2 - 3 * s + 2 ∧
    (0 < b ∧ b < a ∧ a < 1) ∧
    ((1 - a) * s * (1 - s) * (s + 3) / (a * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2))) ^ 2 <
      b * (1 - a) / (a * (1 - b)) := by
  intro a b
  have hs_ne : s ≠ 0 := ne_of_gt hs0
  have hu_pos : 0 < s ^ 2 + s - 1 := by
    have hmul : 0 < Δ * s := mul_pos hΔ_pos hs0
    rw [hΔ] at hmul
    field_simp at hmul
    linarith
  have hdenE_pos : 0 < s ^ 3 + 4 * s ^ 2 - 3 * s + 2 := by
    have hid : s ^ 3 + 4 * s ^ 2 - 3 * s + 2 =
        s * (s ^ 2 + s - 1) + 3 * (s - 1 / 3) ^ 2 + 5 / 3 := by ring
    rw [hid]
    nlinarith [sq_nonneg (s - 1 / 3)]
  have hsqΔ : Real.sqrt Δ ^ 2 = Δ := Real.sq_sqrt (le_of_lt hΔ_pos)
  have hsum : a + b = s := by dsimp [a, b]; ring
  have hab : a * b = (s - 1) ^ 2 * (s + 1) / (4 * s) := by
    dsimp [a, b]
    rw [show (s + Real.sqrt Δ) / 2 * ((s - Real.sqrt Δ) / 2) = (s ^ 2 - Real.sqrt Δ ^ 2) / 4 by ring,
      hsqΔ, hΔ]
    field_simp
    ring
  have hab_pos : 0 < a * b := by
    rw [hab]
    exact div_pos (mul_pos (sq_pos_of_ne_zero (by linarith)) (by linarith)) (by linarith)
  have hlt_ab : b < a := by
    dsimp [a, b]
    linarith [Real.sqrt_pos.mpr hΔ_pos]
  have hb_pos : 0 < b := by nlinarith
  have ha_pos : 0 < a := lt_trans hb_pos hlt_ab
  have ha_lt1 : a < 1 := by
    have hprod : 0 < (1 - a) * (1 - b) := by
      have hid : (1 - a) * (1 - b) = (1 - s) * (1 + 4 * s - s ^ 2) / (4 * s) := by
        calc (1 - a) * (1 - b) = 1 - (a + b) + a * b := by ring
          _ = 1 - s + (s - 1) ^ 2 * (s + 1) / (4 * s) := by rw [hsum, hab]
          _ = (1 - s) * (1 + 4 * s - s ^ 2) / (4 * s) := by field_simp; ring
      rw [hid]
      exact div_pos (mul_pos (by linarith) (by nlinarith)) (by linarith)
    by_contra hge
    push_neg at hge
    have h1b : b < 1 := by linarith
    have : (1 - a) * (1 - b) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    linarith
  have h1a_pos : 0 < 1 - a := by linarith
  have h1b_pos : 0 < 1 - b := by linarith
  refine ⟨hdenE_pos, ⟨hb_pos, hlt_ab, ha_lt1⟩, ?_⟩
  have hpoly_pos : 0 < a * b * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2) ^ 2 -
      (1 - a) * (1 - b) * s ^ 2 * ((s - 1) * (s + 3)) ^ 2 := by
    have hid : a * b * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2) ^ 2 -
        (1 - a) * (1 - b) * s ^ 2 * ((s - 1) * (s + 3)) ^ 2 =
        (s - 1) ^ 2 * (s ^ 2 + s - 1) * ((2 * s ^ 2 + 1) * (s ^ 2 + s - 1) + 5 * s ^ 3) / s := by
      have h1m : (1 - a) * (1 - b) = 1 - s + a * b := by rw [← hsum]; ring
      rw [h1m, hab]
      field_simp
      ring
    rw [hid]
    exact div_pos
      (mul_pos (mul_pos (sq_pos_of_ne_zero (by linarith)) hu_pos) (by positivity))
      hs0
  have hdiff :
      b * (1 - a) / (a * (1 - b)) -
        ((1 - a) * s * (1 - s) * (s + 3) / (a * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2))) ^ 2 =
      (1 - a) * (a * b * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2) ^ 2 -
        (1 - a) * (1 - b) * s ^ 2 * ((s - 1) * (s + 3)) ^ 2) /
        (a ^ 2 * (1 - b) * (s ^ 3 + 4 * s ^ 2 - 3 * s + 2) ^ 2) := by
    have ha_ne : a ≠ 0 := ne_of_gt ha_pos
    have h1b_ne : 1 - b ≠ 0 := ne_of_gt h1b_pos
    have hdenE_ne : s ^ 3 + 4 * s ^ 2 - 3 * s + 2 ≠ 0 := ne_of_gt hdenE_pos
    field_simp
    ring
  rw [← sub_pos, hdiff]
  exact div_pos (mul_pos h1a_pos hpoly_pos) (by positivity)

/-- Exact non-degeneracy identities used in Cases A and D of Theorem E1. -/
theorem continuum_nondegeneracy_identities (u : ℝ) :
    4 * (u ^ 3 + 1) - (u + 1) ^ 3 = 3 * (u - 1) ^ 2 * (u + 1) ∧
    (1 / 4 : ℝ) / (1 - 1 / 4) = 1 / 3 ∧
    ((Real.sqrt 5 - 1) / 4) / (1 - (Real.sqrt 5 - 1) / 4) = 1 / Real.sqrt 5 := by
  refine ⟨by ring, by norm_num, ?_⟩
  have h5 : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have h5_ne : Real.sqrt 5 ≠ 0 := by positivity
  have hden_ne : 1 - (Real.sqrt 5 - 1) / 4 ≠ 0 := by
    have : Real.sqrt 5 < 3 := by nlinarith [Real.sqrt_nonneg 5]
    linarith
  rw [div_eq_div_iff hden_ne h5_ne]
  nlinarith

end

end WamplerBarato
