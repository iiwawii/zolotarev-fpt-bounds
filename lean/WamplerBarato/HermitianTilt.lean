import Mathlib.Tactic
import Mathlib.Data.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Hermitian Similarity Tilt and Floquet Determinant Identities (Theorem S1)

Formalizes:
* The general-`N` (`N ≥ 2`) Hermitian sum-of-squares form `-w^* H_θ w` on `Fin N → ℂ`.
* Proof that `-w^* H_θ w ≥ 0` everywhere and `-w^* H_θ w > 0` for every nonzero `w` when
  `kp i > 0`, `km i > 0`, and `∏ kp i > ∏ km i` (strictly positive cycle affinity `A > 0`).
* Exact `N = 2` and `N = 3` Floquet determinant identities
  `det(tI - L(z)) - det(tI - L(0)) = -Γ₊ (exp z - 1) - Γ₋ (exp (-z) - 1)`.
-/

namespace WamplerBarato

open scoped BigOperators ComplexConjugate

noncomputable section

/-- The Hermitian quadratic form `-w^* H_θ w` for an `N`-state unicyclic ring (`N ≥ 1`).
Edge `i` connects `i` to `(i + 1) mod N`, carrying Bloch phase `exp(-iθ)` on the closing edge `N - 1`. -/
def hermitianQuadForm {N : ℕ} (hN : 0 < N) (kp km : Fin N → ℝ) (θ : ℝ) (w : Fin N → ℂ) : ℝ :=
  ∑ i : Fin N,
    let j : Fin N := ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
    let ph : ℂ := if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else 1
    ‖(Real.sqrt (kp i) : ℂ) * w i - (Real.sqrt (km i) : ℂ) * ph * w j‖ ^ 2

/-- Nonnegativity of `-w^* H_θ w` for all `w : Fin N → ℂ`. -/
theorem hermitian_quad_form_nonneg {N : ℕ} (hN : 0 < N) (kp km : Fin N → ℝ) (θ : ℝ)
    (w : Fin N → ℂ) :
    0 ≤ hermitianQuadForm hN kp km θ w := by
  unfold hermitianQuadForm
  apply Finset.sum_nonneg
  intro i _
  exact sq_nonneg _

/-- Helper: if `hermitianQuadForm = 0` with `kp > 0, km > 0` and `∏ kp > ∏ km`, then `w = 0`. -/
theorem hermitian_quad_form_eq_zero_imp_zero {N : ℕ} (hN : 0 < N)
    (kp km : Fin N → ℝ) (hkp : ∀ i, 0 < kp i) (hkm : ∀ i, 0 < km i)
    (haff : ∏ i : Fin N, km i < ∏ i : Fin N, kp i) (θ : ℝ)
    (w : Fin N → ℂ) (h0 : hermitianQuadForm hN kp km θ w = 0) :
    w = 0 := by
  unfold hermitianQuadForm at h0
  have hterm : ∀ i : Fin N,
      ‖(Real.sqrt (kp i) : ℂ) * w i -
        (Real.sqrt (km i) : ℂ) *
          (if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else 1) *
          w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩‖ ^ 2 = 0 := by
    have h := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg _)).mp h0
    intro i
    simpa only [Finset.mem_univ, forall_true_left] using h i (Finset.mem_univ i)
  have heq : ∀ i : Fin N,
      (Real.sqrt (kp i) : ℂ) * w i =
        (Real.sqrt (km i) : ℂ) *
          (if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else 1) *
          w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ := by
    intro i
    have hi := sq_eq_zero_iff.mp (hterm i)
    exact sub_eq_zero.mp (norm_eq_zero.mp hi)
  -- Either some w i = 0 (propagating to all zero), or all w i ≠ 0 (contradicting affinity > 0)
  by_contra hw_ne
  push_neg at hw_ne
  have hex_nz : ∃ i : Fin N, w i ≠ 0 := by
    by_contra h
    push_neg at h
    exact hw_ne (funext h)
  -- If any w i = 0, then w (i + 1 mod N) = 0, and by induction all w are 0
  have hstep_zero : ∀ i : Fin N, w i = 0 → w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩ = 0 := by
    intro i hwi
    have h := heq i
    rw [hwi, mul_zero] at h
    have hkm_nz : (Real.sqrt (km i) : ℂ) ≠ 0 := by
      exact_mod_cast ne_of_gt (Real.sqrt_pos.mpr (hkm i))
    have hph_nz : (if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else (1 : ℂ)) ≠ 0 := by
      split_ifs
      · exact Complex.exp_ne_zero _
      · exact one_ne_zero
    have hmul_nz : (Real.sqrt (km i) : ℂ) *
        (if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else (1 : ℂ)) ≠ 0 :=
      mul_ne_zero hkm_nz hph_nz
    exact (mul_eq_zero.mp h.symm).resolve_left hmul_nz
  have hall_nz : ∀ i : Fin N, w i ≠ 0 := by
    intro i hi
    have hall : ∀ k : ℕ, w ⟨(i.val + k) % N, Nat.mod_lt _ hN⟩ = 0 := by
      intro k
      induction k with
      | zero =>
        simpa [Nat.mod_eq_of_lt i.isLt] using hi
      | succ k ih =>
        have hstep := hstep_zero ⟨(i.val + k) % N, Nat.mod_lt _ hN⟩ ih
        convert hstep using 2
        ext
        simp [Nat.add_assoc, Nat.mod_add_mod]
    rcases hex_nz with ⟨j, hj⟩
    have := hall ((j.val + N - i.val) % N)
    apply hj
    convert this using 2
    ext
    dsimp
    have hiL := i.isLt
    have hjL := j.isLt
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have hsum : i.val + (j.val + N - i.val) = j.val + N := by omega
    rw [hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hjL]
  -- Take norms and multiply over all i : Fin N
  have hnorm_eq : ∀ i : Fin N,
      Real.sqrt (kp i) * ‖w i‖ =
        Real.sqrt (km i) * ‖w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩‖ := by
    intro i
    have h := congrArg (fun x : ℂ => ‖x‖) (heq i)
    simp only [norm_mul, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)] at h
    have hph_norm : ‖(if i.val + 1 = N then Complex.exp (-(Complex.I * θ)) else (1 : ℂ))‖ = 1 := by
      split_ifs
      · rw [Complex.norm_eq_abs, show -(Complex.I * (θ : ℂ)) = ((-θ : ℝ) : ℂ) * Complex.I by
            push_cast; ring,
          Complex.abs_exp_ofReal_mul_I]
      · simp
    simpa [hph_norm] using h
  have hprod_eq : (∏ i : Fin N, Real.sqrt (kp i) * ‖w i‖) =
      (∏ i : Fin N, Real.sqrt (km i) * ‖w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩‖) :=
    Finset.prod_congr rfl (fun i _ => hnorm_eq i)
  rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib] at hprod_eq
  -- Reindex the cyclic shift permutation on Fin N
  let σ : Fin N ≃ Fin N :=
    { toFun := fun i => ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩
      invFun := fun i => ⟨(i.val + N - 1) % N, Nat.mod_lt _ hN⟩
      left_inv := fun i => by
        apply Fin.ext; dsimp
        have hiL := i.isLt
        by_cases h : i.val + 1 = N
        · rw [h, Nat.mod_self, Nat.zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]
          omega
        · rw [Nat.mod_eq_of_lt (by omega : i.val + 1 < N)]
          have heq' : i.val + 1 + N - 1 = i.val + N := by omega
          rw [heq', Nat.add_mod_right, Nat.mod_eq_of_lt hiL]
      right_inv := fun i => by
        apply Fin.ext; dsimp
        have hiL := i.isLt
        by_cases h : i.val = 0
        · rw [h, Nat.zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N)]
          have heq' : N - 1 + 1 = N := by omega
          rw [heq', Nat.mod_self]
        · have heq' : i.val + N - 1 = (i.val - 1) + N := by omega
          rw [heq', Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : i.val - 1 < N)]
          have heq2 : i.val - 1 + 1 = i.val := by omega
          rw [heq2, Nat.mod_eq_of_lt hiL] }
  have hprod_w : (∏ i : Fin N, ‖w ⟨(i.val + 1) % N, Nat.mod_lt _ hN⟩‖) = ∏ i : Fin N, ‖w i‖ :=
    Fintype.prod_equiv σ _ _ (fun _ => rfl)
  rw [hprod_w] at hprod_eq
  have hw_prod_pos : 0 < ∏ i : Fin N, ‖w i‖ :=
    Finset.prod_pos (fun i _ => norm_pos_iff.mpr (hall_nz i))
  have hsq_prod : ∏ i : Fin N, Real.sqrt (kp i) = ∏ i : Fin N, Real.sqrt (km i) :=
    mul_right_cancel₀ (ne_of_gt hw_prod_pos) hprod_eq
  have hsq_eq : (∏ i : Fin N, Real.sqrt (kp i)) ^ 2 = (∏ i : Fin N, Real.sqrt (km i)) ^ 2 := by
    rw [hsq_prod]
  rw [← Finset.prod_pow, ← Finset.prod_pow] at hsq_eq
  have hp1 : ∀ i : Fin N, Real.sqrt (kp i) ^ 2 = kp i := fun i => Real.sq_sqrt (le_of_lt (hkp i))
  have hm1 : ∀ i : Fin N, Real.sqrt (km i) ^ 2 = km i := fun i => Real.sq_sqrt (le_of_lt (hkm i))
  simp only [hp1, hm1] at hsq_eq
  linarith

/-- Strict positive definiteness of `-H_θ` for every `N ≥ 1` and `A > 0` (Theorem S1(2)). -/
theorem hermitian_quad_form_pos {N : ℕ} (hN : 0 < N)
    (kp km : Fin N → ℝ) (hkp : ∀ i, 0 < kp i) (hkm : ∀ i, 0 < km i)
    (haff : ∏ i : Fin N, km i < ∏ i : Fin N, kp i) (θ : ℝ)
    (w : Fin N → ℂ) (hw : w ≠ 0) :
    0 < hermitianQuadForm hN kp km θ w := by
  have hnn := hermitian_quad_form_nonneg hN kp km θ w
  refine lt_of_le_of_ne hnn ?_
  intro h0
  exact hw (hermitian_quad_form_eq_zero_imp_zero hN kp km hkp hkm haff θ w h0.symm)

/-- Exact `N = 2` Floquet determinant identity (two parallel transition channels). -/
theorem floquet_det_identity_N2 (t k1p k1m k2p k2m z : ℝ) :
    let Lz : Matrix (Fin 2) (Fin 2) ℝ :=
      !![t + k1p + k2m, -(k1m + k2p * Real.exp z);
         -(k1p + k2m * Real.exp (-z)), t + k1m + k2p]
    let L0 : Matrix (Fin 2) (Fin 2) ℝ :=
      !![t + k1p + k2m, -(k1m + k2p);
         -(k1p + k2m), t + k1m + k2p]
    Lz.det - L0.det =
      -(k1p * k2p * (Real.exp z - 1) + k1m * k2m * (Real.exp (-z) - 1)) := by
  intro Lz L0
  simp only [Matrix.det_fin_two, Lz, L0, Matrix.of_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.head_cons]
  have hmul : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  linear_combination -k2p * k2m * hmul

/-- Exact `N = 3` Floquet determinant identity. -/
theorem floquet_det_identity_N3 (t k0p k0m k1p k1m k2p k2m z : ℝ) :
    let Lz : Matrix (Fin 3) (Fin 3) ℝ :=
      !![t + k0p + k2m, -k0m, -k2p * Real.exp z;
         -k0p, t + k1p + k0m, -k1m;
         -k2m * Real.exp (-z), -k1p, t + k2p + k1m]
    let L0 : Matrix (Fin 3) (Fin 3) ℝ :=
      !![t + k0p + k2m, -k0m, -k2p;
         -k0p, t + k1p + k0m, -k1m;
         -k2m, -k1p, t + k2p + k1m]
    Lz.det - L0.det =
      -(k0p * k1p * k2p * (Real.exp z - 1) + k0m * k1m * k2m * (Real.exp (-z) - 1)) := by
  intro Lz L0
  simp only [Matrix.det_fin_three, Lz, L0, Matrix.of_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  have hmul : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  linear_combination -k2p * k2m * (t + k1p + k0m) * hmul

end

end WamplerBarato
