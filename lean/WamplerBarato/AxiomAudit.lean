import WamplerBarato

/-!
# Axiom Audit

Verifies every main formalized theorem depends ONLY on standard Lean 4 axioms
(`propext`, `Classical.choice`, `Quot.sound`), with zero `sorryAx` and zero custom axioms.
-/

#print axioms WamplerBarato.S_FPT_eq
#print axioms WamplerBarato.K_FPT_eq
#print axioms WamplerBarato.S_FPT_scale_invariant
#print axioms WamplerBarato.K_FPT_scale_invariant
#print axioms WamplerBarato.s_unif_pos
#print axioms WamplerBarato.k_unif_pos

#print axioms WamplerBarato.hermitian_quad_form_pos
#print axioms WamplerBarato.floquet_det_identity_N2
#print axioms WamplerBarato.floquet_det_identity_N3

#print axioms WamplerBarato.T3_second_deriv_lt
#print axioms WamplerBarato.T4_second_deriv_lt
#print axioms WamplerBarato.stationary_S_second_deriv_neg
#print axioms WamplerBarato.stationary_K_second_deriv_neg
#print axioms WamplerBarato.N2_skewness_le
#print axioms WamplerBarato.N2_kurtosis_le
#print axioms WamplerBarato.N2_kurtosis_eq_iff

#print axioms WamplerBarato.bif_S_strict_mono
#print axioms WamplerBarato.bif_K_strict_mono
#print axioms WamplerBarato.N3_PS_at_one
#print axioms WamplerBarato.N3_QK_at_one
#print axioms WamplerBarato.pell_zolotarev_S_deriv_num
#print axioms WamplerBarato.pell_zolotarev_K_deriv_num
#print axioms WamplerBarato.stepA_S_t1_gt_s0
#print axioms WamplerBarato.stepA_K_t1_gt_s0
#print axioms WamplerBarato.stepA_involution_factor
#print axioms WamplerBarato.stepB_rhsK_deriv_le_rhsS_deriv
#print axioms WamplerBarato.stepC_S_pos
#print axioms WamplerBarato.stepC_NK_pos

#print axioms WamplerBarato.S_branch_ordering
#print axioms WamplerBarato.S_branch_modulus
#print axioms WamplerBarato.S_branch_optimality
#print axioms WamplerBarato.S_branch_T3_reduction
#print axioms WamplerBarato.K_branch_optimality
#print axioms WamplerBarato.K_branch_T4_reduction
#print axioms WamplerBarato.exact_onset_S_over_Q
#print axioms WamplerBarato.large_A_S_r4_cancellation
#print axioms WamplerBarato.large_A_K_delta4_coeff
#print axioms WamplerBarato.S_branch_monotonicity_algebraic
#print axioms WamplerBarato.K_branch_monotonicity_algebraic
#print axioms WamplerBarato.continuum_nondegeneracy_identities

#print axioms WamplerBarato.trap_floquet_factorization_N3
#print axioms WamplerBarato.trap_rescaled_quadratic_limits
#print axioms WamplerBarato.theta_floquet_identity
#print axioms WamplerBarato.exact_integer_theta_breaks_both_floors
#print axioms WamplerBarato.two_channel_S_slope_global_min
#print axioms WamplerBarato.two_channel_K_slope_global_min

#print axioms WamplerBarato.hitting_site_shift_exact
#print axioms WamplerBarato.cyclic_sum_invariant
#print axioms WamplerBarato.mixture_cgf_diff_exact
#print axioms WamplerBarato.backward_crossing_counterexample
