# General-Position Lower Bounds, Mixed-Cut Exclusions, and Odd-Field Symmetry Obstructions for $3\times 3$ Matrix Multiplication

**Authors:** Peiwei Wu (ORCID [0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669)) and Qian Peng (ORCID [0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485), corresponding author: `qianpeng@student.unimelb.edu.au`)

## Overview

This repository accompanies the preprint *General-Position Lower Bounds, Mixed-Cut Exclusions, and Odd-Field Symmetry Obstructions for $3\times 3$ Matrix Multiplication*.

### Main Results
1. **General-Position Rank-19 Exclusion over $\mathbb{C}$:** No 19-term decomposition of $\langle 3,3,3\rangle$ over $\mathbb{C}$ can have all three factor lists $(a_s), (b_s), (c_s)$ in linear general position in $\mathbb{P}^8$ (every 9 independent).
2. **Mixed-Cut Inequality & Rational Normal Curve Exclusion:** For every linear map $P: M_3 \to M_{m,n}$ with crossed matrix $\mathcal{C}(P)_{(u,j),(v,i)} = P_{uv, ij}$, $3\,\operatorname{rank}\mathcal{C}(P) \le \sum_s \operatorname{rank} P(a_s)$. Consequently, any decomposition whose first factors lie on a rational normal curve in $\mathbb{P}^8$ (in arbitrary projective coordinates) requires at least 27 terms, proved via 9 block-Hankel cuts and minimal graded free resolutions over $\mathbb{C}[x,y]$.
3. **All-Invertible Koszul Counterprofile & Dependent-9 Wall:** An explicit 19-point configuration of invertible rank-3 matrices in linear general position satisfies all 27,132 one-sided sextuple Koszul tests and the identity cut ($\sum \operatorname{rank}(a_s) = 57$), yet is eliminated by one $3\times 3$ mixed cut. We also establish the two-sided matched cut, its codimension-4 bad-pair incidence geometry, and the exact dependent-9 feasibility locus.
4. **Odd-Field Rank-22 Obstructions & Exhaustive $\mathbb{F}_3$ Certificates:** We prove algebraic incompatibility of two free Heisenberg-Weyl conjugation orbits with cyclic factor symmetry $\tau$ at rank 22, certify exhaustively via C++20 block-join solvers that both $K \times \langle\tau\rangle$ (`1+3+6+12`) and tetrahedral $A_4 = K \rtimes \langle\eta\rangle$ (`4+6+12`) have zero rank-22 solutions over $\mathbb{F}_3$, and describe smooth-conic `3 <-> 3` rebasing moves specific to characteristic $\neq 2$.

## Repository Layout
- `tensor_rank_3x3_general_position.pdf` — Compiled preprint PDF
- `manuscript/tensor_rank_3x3_general_position.tex` — Complete LaTeX source
- `verify_all.py` — Pure Python standard-library exact-rational verification script
- `verification/solve_1_3_6_12_f3.cpp`, `verification/solve_a4_4_6_12_f3.cpp` — Standalone exhaustive C++20 $\mathbb{F}_3$ solvers
- `verification/conic_fp_hunter.cpp` — Standalone C++20 characteristic-$\neq 2$ conic-rebasing explorer
- `verification/summary_seed17.json`, `verification/summary_seed913.json` — Deterministic verification outputs
- `SHA256SUMS.txt` — SHA-256 checksums for release integrity

## Reproducing the Verification
```bash
python3 -B -W error verify_all.py --seed 17
python3 -B -W error verify_all.py --seed 913
g++ -O3 -std=c++20 verification/solve_1_3_6_12_f3.cpp -o /tmp/solve_1_3_6_12_f3 && /tmp/solve_1_3_6_12_f3
g++ -O3 -std=c++20 verification/solve_a4_4_6_12_f3.cpp -o /tmp/solve_a4_4_6_12_f3 && /tmp/solve_a4_4_6_12_f3
```
No third-party Python packages are required.

## Author Contributions and Use of AI
Peiwei Wu and Qian Peng conceived the research program, posed the general-position lower-bound and odd-field rank-22 obstruction questions, directed the proof strategy, and take responsibility for the content of the paper. AI assistants (Codex and Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
