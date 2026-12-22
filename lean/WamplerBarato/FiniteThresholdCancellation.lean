import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Conditional Finite-Threshold Zero-Bias Cancellation (Theorems S14–S15 / E6–E7)

Formalizes:
* Lifted cycle potential `deltaS` on `ℤ` for arbitrary `N ≥ 1`, `A > 0`, and corrected
  nonnegative backward-crossing barrier `S_back ≥ 0` (including `m ≤ i`).
* `hitting_site_shift_exact`: under `S1 > S_back`, `m_i(S1 + m * A) = m_i(S1) + m * N`
  identically, even when `φ` is non-monotone.
* `cyclic_sum_invariant`: cyclic invariance of full-cycle sums `∑_{t < N} f((r0 + t) mod N) = ∑_r f r`.
* `mixture_cgf_diff_exact`: when every conditional MGF factorizes as `M2 i = M1 i * M_cyc ^ m`,
  the mixture CGF difference equals `m * log M_cyc` for any initial weights `π`.
* `backward_crossing_counterexample`: explicit check that `(-5, 3, 4), A = 2, S1 = 1` violates
  `S1 > S_back` because the backward step `1 → 0` produces `ΔS = +5 ≥ 3 > 1`.
-/

namespace WamplerBarato

open scoped BigOperators

section LiftedChain

variable {N : ℕ} (hN : 0 < N)

/-- Lifted entropy production `ΔS(i → qN + r) = q * A + φ(r) - φ(i)` on the universal cover `ℤ`. -/
def deltaS (A : ℝ) (φ : Fin N → ℝ) (i : Fin N) (m : ℤ) : ℝ :=
  let q : ℤ := m / (N : ℤ)
  let r : Fin N := ⟨(m % (N : ℤ)).toNat, by
    have hN_z : (0 : ℤ) < (N : ℤ) := by exact_mod_cast hN
    have hnn : 0 ≤ m % (N : ℤ) := Int.emod_nonneg m (ne_of_gt hN_z)
    have hlt : m % (N : ℤ) < (N : ℤ) := Int.emod_lt_of_pos m hN_z
    omega⟩
  (q : ℝ) * A + φ r - φ i

/-- Periodicity of `deltaS` under shifting the lifted site by `m * N`. -/
theorem deltaS_shift (A : ℝ) (φ : Fin N → ℝ) (i : Fin N) (k : ℤ) (m : ℕ) :
    deltaS hN A φ i (k + (m : ℤ) * (N : ℤ)) = deltaS hN A φ i k + (m : ℝ) * A := by
  unfold deltaS
  have hN_z : (N : ℤ) ≠ 0 := by exact_mod_cast ne_of_gt hN
  have hdiv : (k + (m : ℤ) * (N : ℤ)) / (N : ℤ) = k / (N : ℤ) + (m : ℤ) :=
    Int.add_mul_ediv_right k (m : ℤ) hN_z
  have hmod : (k + (m : ℤ) * (N : ℤ)) % (N : ℤ) = k % (N : ℤ) :=
    Int.add_mul_emod_self
  simp only [hdiv, hmod, Int.cast_add, Int.cast_natCast]
  ring

/-- Key shift lemma (Theorem E7 / S15): if `S1` strictly exceeds the backward-crossing barrier
(all `k' ≤ i`), then the first lifted site reaching `S1 + m * A` shifts by exactly `m * N`,
even when `φ` is non-monotone. -/
theorem hitting_site_shift_exact (A S1 : ℝ) (φ : Fin N → ℝ) (i : Fin N) (m : ℕ)
    (m1 : ℤ)
    (hback : ∀ k' : ℤ, k' ≤ (i.val : ℤ) → deltaS hN A φ i k' < S1)
    (hgt : (i.val : ℤ) < m1)
    (hhit : S1 ≤ deltaS hN A φ i m1)
    (hmin : ∀ k : ℤ, (i.val : ℤ) < k → k < m1 → deltaS hN A φ i k < S1) :
    (i.val : ℤ) < m1 + (m : ℤ) * (N : ℤ) ∧
    S1 + (m : ℝ) * A ≤ deltaS hN A φ i (m1 + (m : ℤ) * (N : ℤ)) ∧
    ∀ k : ℤ, (i.val : ℤ) < k → k < m1 + (m : ℤ) * (N : ℤ) →
      deltaS hN A φ i k < S1 + (m : ℝ) * A := by
  refine ⟨by have hnn : (0 : ℤ) ≤ (m : ℤ) * (N : ℤ) := by positivity
             omega, ?_, ?_⟩
  · rw [deltaS_shift]; linarith
  · intro k hk_lo hk_hi
    set k' : ℤ := k - (m : ℤ) * (N : ℤ)
    have hk_eq : k = k' + (m : ℤ) * (N : ℤ) := by omega
    rw [hk_eq, deltaS_shift]
    have hk'_lt : k' < m1 := by omega
    by_cases hle : k' ≤ (i.val : ℤ)
    · linarith [hback k' hle]
    · push_neg at hle
      linarith [hmin k' hle hk'_lt]

/-- Cyclic invariance of full-cycle sums on `Fin N` (used in Theorem E7 / S15 to show
`T_m^cyc` has a distribution independent of the hitting residue `r_i`). -/
theorem cyclic_sum_invariant (f : Fin N → ℝ) (r0 : Fin N) :
    ∑ t : Fin N, f ⟨(r0.val + t.val) % N, Nat.mod_lt _ hN⟩ = ∑ r : Fin N, f r := by
  let σ : Fin N ≃ Fin N :=
    { toFun := fun t => ⟨(r0.val + t.val) % N, Nat.mod_lt _ hN⟩
      invFun := fun r => ⟨(r.val + N - r0.val) % N, Nat.mod_lt _ hN⟩
      left_inv := fun t => by
        apply Fin.ext; dsimp
        have hrL := r0.isLt; have htL := t.isLt
        by_cases h : r0.val + t.val < N
        · rw [Nat.mod_eq_of_lt h]
          have heq1 : r0.val + t.val + N - r0.val = t.val + N := by omega
          rw [heq1, Nat.add_mod_right, Nat.mod_eq_of_lt htL]
        · have hsub : r0.val + t.val = (r0.val + t.val - N) + N := by omega
          rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : r0.val + t.val - N < N)]
          have heq2 : r0.val + t.val - N + N - r0.val = t.val := by omega
          rw [heq2, Nat.mod_eq_of_lt htL]
      right_inv := fun r => by
        apply Fin.ext; dsimp
        have hrL := r0.isLt; have hrrL := r.isLt
        by_cases h : r0.val ≤ r.val
        · have heq1 : r.val + N - r0.val = (r.val - r0.val) + N := by omega
          rw [heq1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : r.val - r0.val < N)]
          have heq2 : r0.val + (r.val - r0.val) = r.val := by omega
          rw [heq2, Nat.mod_eq_of_lt hrrL]
        · rw [Nat.mod_eq_of_lt (by omega : r.val + N - r0.val < N)]
          have heq2 : r0.val + (r.val + N - r0.val) = r.val + N := by omega
          rw [heq2, Nat.add_mod_right, Nat.mod_eq_of_lt hrrL] }
  exact Fintype.sum_equiv σ _ _ (fun _ => rfl)

/-- Exact zero-bias mixture CGF cancellation (Theorem E7 / S15):
when every conditional MGF factorizes as `M2 i = M1 i * M_cyc ^ m` (independent cycle block
with distribution independent of starting state `i`), the mixture CGF difference equals
`m * log M_cyc` for any initial weights `π`, yielding `K_j(S2) - K_j(S1) = m * κ_j^cyc`
for every cumulant order `j ≥ 1`. -/
theorem mixture_cgf_diff_exact (π M1 M2 : Fin N → ℝ) (m : ℕ) (M_cyc : ℝ)
    (hM1_pos : 0 < ∑ i : Fin N, π i * M1 i)
    (hMcyc_pos : 0 < M_cyc)
    (hfac : ∀ i : Fin N, M2 i = M1 i * M_cyc ^ m) :
    Real.log (∑ i : Fin N, π i * M2 i) - Real.log (∑ i : Fin N, π i * M1 i) =
      (m : ℝ) * Real.log M_cyc := by
  have hsum : (∑ i : Fin N, π i * M2 i) = (∑ i : Fin N, π i * M1 i) * M_cyc ^ m := by
    calc (∑ i : Fin N, π i * M2 i)
        = ∑ i : Fin N, (π i * M1 i) * M_cyc ^ m := by
            apply Finset.sum_congr rfl; intro i _; rw [hfac i]; ring
      _ = (∑ i : Fin N, π i * M1 i) * M_cyc ^ m := (Finset.sum_mul _ _ _).symm
  rw [hsum, Real.log_mul (ne_of_gt hM1_pos) (ne_of_gt (pow_pos hMcyc_pos m)), Real.log_pow]
  ring

/-- Explicit backward-crossing counterexample (`(-5, 3, 4), A = 2, i = 1`):
a single backward step `1 → 0` yields `ΔS(1 → 0) = +5`, violating `S_th > S_back` at both `S1 = 1`
and `S2 = 3 = S1 + A`. -/
theorem backward_crossing_counterexample :
    let h3 : 0 < 3 := by decide
    let φ : Fin 3 → ℝ := ![0, -5, -2]
    deltaS h3 2 φ ⟨1, by decide⟩ 0 = 5 ∧
    (3 : ℝ) ≤ deltaS h3 2 φ ⟨1, by decide⟩ 0 := by
  intro h3 φ
  have hval : deltaS h3 2 φ ⟨1, by decide⟩ 0 = 5 := by
    unfold deltaS
    norm_num [φ]
  exact ⟨hval, by linarith⟩

end LiftedChain

end WamplerBarato
