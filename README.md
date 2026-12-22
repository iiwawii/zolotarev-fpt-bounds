# Zolotarev Spectral Bounds on First-Passage-Time Skewness and Kurtosis in Markov Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25531809.svg)](https://doi.org/10.5281/zenodo.25531809) [![Hexagon](https://img.shields.io/badge/Hexagon-2612.06037-2b6cb0)](https://hexagonmath.org/2612.06037)

Author: Maolin Wang

This repository contains the paper, standalone Python solvers, and supporting Lean 4 formalization for exact lower and upper bounds on threshold-scaled first-passage-time (FPT) skewness $`S_{\mathrm{FPT}}`$ and excess kurtosis $`K_{\mathrm{FPT}}`$ in continuous-time Markov networks.

- Paper: [`paper/main.pdf`](paper/main.pdf) ([source](paper/main.tex), self-contained manuscript with Appendices S1–S12)
- Solvers: [`src/`](src/) (`wb_zolotarev.py` and `extensions/`)
- Verification suites: [`tests/`](tests/) (`verify_all_theorems.py` and `verify_extensions.py`)
- Lean 4 modules: [`lean/`](lean/) (58 supporting algebraic, spectral, and discrete-structure lemmas; 50 audited with standard axioms only)
- Zenodo archive (v1.0.0): [https://doi.org/10.5281/zenodo.25531809](https://doi.org/10.5281/zenodo.25531809) (all versions: [https://doi.org/10.5281/zenodo.25531808](https://doi.org/10.5281/zenodo.25531808))
- Hexagon preprint: [hexagon:2612.06037](https://hexagonmath.org/2612.06037)

## Core method

1. Floquet-Chebyshev spectral mapping. For any pure $`N`$-state unicyclic Markov ring (a single bidirectional cycle without branches) with cycle affinity $`A > 0`$, a Hermitian similarity tilt $`H_\theta = D^{-1}L(-A/2 + i\theta)D`$ maps the normalized Floquet discriminant $`R(t)`$ onto the Chebyshev band-polynomial class $`\mathcal{P}_N(A)`$. All FPT cumulants up to fourth order depend exclusively on $`R \in \mathcal{P}_N^{\mathrm{norm}}(A)`$, and periodic Jacobi inverse spectral theory plus a Doob $`h`$-transform ensures every polynomial in $`\mathcal{P}_N(A)`$ is realized by a positive-rate Markov ring.
2. Fixed-variance Zolotarev reduction. Parameterizing $`\mathcal{P}_d^{\mathrm{norm}}(A)`$ by its band-gap amplitudes $`g_j \ge 1`$ and imposing a fixed scaled variance $`v`$ yields a Vandermonde-KKT theorem that rules out multi-gap extrema. Every fixed-$`v`$ extremum opens at most one spectral gap: the outermost gap gives the lower Zolotarev curve $`Z_{m,h}`$ and the innermost gap gives the upper Zolotarev curve $`\widetilde{Z}_{N,h}`$.
3. Continuum limit and spectral breaking. Sending $`N \to \infty`$ yields explicit elliptic-integral upper envelopes via a four-band-edge Pell-Zolotarev ODE. Leaving pure cycles (branched traps or multicyclic $`\Theta`$ graphs) can introduce unremovable poles in the rational Floquet relation that break the sharp unicyclic bounds.

![Normalized Floquet discriminants for uniform, lower Zolotarev, and upper Zolotarev polynomials](figures/fig1_spectral_zolotarev.png)

## Core results

### 1. Sharp Finite-$`N`$ Bounds and Symmetry-Breaking Phase Diagram

Strict concavity along $`Z_{m,h}`$ proves the general-$`N`$ Wampler-Barato lower bounds for every $`N \ge 2`$ and $`A > 0`$:

$$
S_{\mathrm{FPT}} \ge \min_{1 \le n \le N} s\!\left(\frac{A}{n}\right), \qquad K_{\mathrm{FPT}} \ge \min_{1 \le n \le N} k\!\left(\frac{A}{n}\right).
$$

Above exact algebraic thresholds $`A_S^{(N)*} \uparrow 2\pi/\sqrt{3} \approx 3.62760`$ and $`A_K^{(N)*} \uparrow 2\pi/5^{1/4} \approx 4.20182`$, four-band-edge Pell-Zolotarev quasiconcavity yields a continuous transition to a unique one-gap upper-maximizing state on $`\widetilde{Z}_{N,h}`$.

![Phase diagram in (N, A) space and variance symmetry-breaking order parameter](figures/fig4_phase_diagram.png)

### 2. Continuum $`N \to \infty`$ Elliptic Envelope and Exact Asymptotics

Below $`A_S^{(\infty)*} = 2\pi/\sqrt{3}`$ and $`A_K^{(\infty)*} = 2\pi/5^{1/4}`$, the continuum upper bounds equal the constant plateaus $`3\sqrt{2}`$ and $`30`$. Above threshold, they admit explicit elliptic-integral parametrizations (at $`A = 6`$: $`S_{\max}^{(\infty)}(6) = 4.9370118681`$, $`K_{\max}^{(\infty)}(6) = 36.7774813102`$), $`C^1`$/non-$`C^2`$ quadratic onset with exact curvatures

$$
c_S^{(\infty)} = \frac{81\sqrt{2}}{32\pi^2} \approx 0.36270229, \qquad c_K^{(\infty)} = \frac{30(3\sqrt{5}-5)}{\pi^2} \approx 5.19231733,
$$

and exponential large-$`A`$ excesses over $`N = 2`$: $`S - S_{\max}^{(2)} = O(A^{3/2}e^{-2A})`$ and $`K - K_{\max}^{(2)} = O(A^2 e^{-2A})`$.

![Continuum elliptic upper bounds, quadratic onset, and finite-size convergence](figures/figE1_continuum_elliptic.png)

### 3. Non-Unicyclic Breaking Mechanisms and the Joint Constraint $`K \ge S^2`$

For every pure unicyclic ring, a one-step Laplace-transform convolution argument and Cauchy-Schwarz imply the joint necessary constraint $`K_{\mathrm{FPT}} \ge S_{\mathrm{FPT}}^2`$ (defining the shaded outer bound in panel a). Three mechanisms break the sharp unicyclic bounds:

- Branched reversible trap (Betti number 1): attaching a dangling trap with escape rate $`\gamma \to 0^+`$ drives $`\sqrt{\gamma}\,S_{\mathrm{FPT}} \to \frac{3}{\sqrt{2}}\sqrt{f_1/r}`$ and $`\gamma\,K_{\mathrm{FPT}} \to 6f_1/r`$.
- Equal-affinity $`\Theta`$ graph: even when both fundamental cycles share the exact affinity $`A = \ln 7`$, the integer-rate network $`(0\leftrightarrow 1):(64,1)`$, $`(1\leftrightarrow 2):(1,32)`$, $`(0\leftrightarrow 3):(128,128)`$, $`(3\leftrightarrow 2):(128,64)`$, $`(2\leftrightarrow 0):(56,16)`$ achieves $`S_{\mathrm{FPT}} = 3.796356 < 3.909729`$ and $`K_{\mathrm{FPT}} = 23.305478 < 25.091337`$.
- Multi-affinity two-channel mixing: mixing a near-equilibrium channel with a high-affinity channel ($`A_2 = a`$) reverses the signs of kurtosis ($`A^{(K=0)} = 15.9905`$) and skewness ($`A^{(S=0)} = 21.7980`$), diverging linearly with global slopes $`-2/(3\sqrt{6})`$ and $`-10 + 2\sqrt{15}`$.

![Multicyclic breaking in the (S, K) plane and exact two-channel lower envelopes](figures/figE2_multicyclic_breaking.png)

### 4. Conditional Finite-Threshold Cancellation and Residual Bias

Raw finite-threshold estimators exhibit $`O(A/S_{\mathrm{th}})`$ boundary bias that can push pure unicyclic rings below $`S_{\mathrm{uni}}^{\min}`$ (panel a). On a unicyclic ring with $`A > 0`$, choosing $`S_1 > S_{\mathrm{back}}(\pi_{\mathrm{init}})`$ and $`S_2 = S_1 + mA`$ ($`m \in \mathbb{N}`$) cancels population cumulant bias identically for all $`j \ge 1`$ (and similarly for single-edge counters with positive net current $`J_{u\to v} > 0`$ on ergodic networks). Matching $`\Delta S / A \in \mathbb{N}`$ is sufficient for the general unicyclic cancellation guarantee: on a uniform 3-ring with $`A = 6.9`$, mismatched pairs $`(25, 65)`$ and $`(36, 72)`$ fall below both asymptotic floors. On a synthetic two-cycle Kinesin-1 model measuring microscopic medium entropy, moderate thresholds exhibit non-monotonic residual bias even at $`\Delta S = 36 = \mathrm{lcm}(4, 18)`$ (panel c), decaying back toward zero at $`S_1 \gg \Delta S`$.

![Finite-threshold bias removal, synthetic Gillespie benchmarks, and Kinesin-1 residual bias](figures/figE3_finite_threshold_inference.png)

## Comparison with existing work

This work was developed independently of Petkov (2026) and Bian/Codex (2026), which are included below for comparison.

| Feature | Wampler & Barato (2022) [arXiv:2110.14540] | Petkov (2026) [hexagon:2611.00566v1] | Bian/Codex (2026) [Zenodo 25431496 / `markov-ring-entropy`] | This work |
| --- | --- | --- | --- | --- |
| General-$`N`$ lower bounds | Conjectured | $`N = 3`$ skewness only | Proved | Proved for all $`N \ge 2`$ via outer-gap $`Z_{m,h}`$ |
| Finite-$`N`$ upper bounds & thresholds | Numerical crossovers (Table 1) | Not addressed | Proved; implicit equations for $`N \ge 5`$ | Exact algebraic $`A_S^{(N)*}, A_K^{(N)*}`$ & unique $`\widetilde{Z}_{N,h^*}`$ |
| $`N \to \infty`$ continuum envelope | Not addressed | Not addressed | Continuum critical points | Explicit elliptic-integral envelope, onset curvatures & $`O(A^{3/2}e^{-2A}) / O(A^2 e^{-2A})`$ excesses |
| Non-unicyclic breaking & joint bound | Multi-affinity examples | Not addressed | Not addressed | Trap blowup, exact $`e^A = 7`$ equal-affinity $`\Theta`$ witness, two-channel slopes & $`K \ge S^2`$ |
| Finite-threshold bias cancellation | Not addressed | Not addressed | Not addressed | Exact conditional unicyclic theorem, unknown-affinity counterexample & multicyclic residual-bias diagnosis |
| Lean 4 formalization | None | None | Companion archive | 58 supporting algebraic/spectral/discrete lemmas (50 audited, standard axioms only; analytic limits paper-level) |

## Repository structure

```text
.
├── paper/       # Self-contained manuscript with Appendices S1-S12 (LaTeX + PDF) and vector figures
├── figures/     # PNG figures used in this README
├── src/         # Standalone Python solvers (core Zolotarev, elliptic continuum, multicyclic, finite-threshold)
├── tests/       # Full verification suites reproducing Tables S1 and S3 (18 checks)
└── lean/        # Lean 4 (v4.16.0 / Mathlib v4.16.0) supporting lemma library and AxiomAudit.lean
```

## Quick start

Compile the paper (TeX Live or MiKTeX with `revtex4-2`):

```bash
cd paper
pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Run the full verification suites (`numpy`, `scipy`, `sympy`, `mpmath`):

```bash
python tests/verify_all_theorems.py
python tests/verify_extensions.py
```

Use the Python solvers directly:

```bash
PYTHONPATH=src python -c "
from extensions import continuum_elliptic as ce, multicyclic_breaking as mb
print('S_max^(inf)(6) =', ce.S_max_inf(6.0))
print('K_max^(inf)(6) =', ce.K_max_inf(6.0))
print('Integer Theta (e^A=7) =', mb.exact_integer_equal_affinity_theta()['S_FPT'])
"
```

Build and audit the Lean 4 lemmas (Lean `v4.16.0`):

```bash
cd lean
lake build
lake env lean WamplerBarato/AxiomAudit.lean
```

The Lean project checks supporting algebraic, spectral, and discrete-structure lemmas. Analytic limit interchanges (elliptic-integral differentiation, Dominated Convergence, $`a \to \infty`$ limits), ODE existence and uniqueness, and Markov stopping-time measure theory are proved analytically in Appendices S1–S12 of `paper/main.pdf`.

## AI disclosure

Maolin Wang selected and formulated the research topic. Most of the mathematical proofs were developed with assistance from Gemini 4 Neon, GPT-6.2, and GPT-6.3. The author reviewed the final manuscript and takes responsibility for its content.
