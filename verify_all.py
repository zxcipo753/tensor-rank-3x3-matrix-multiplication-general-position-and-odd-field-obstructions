#!/usr/bin/env python3
"""
Standalone pure-stdlib verification suite (exact rational arithmetic) for:
  "General-Position Lower Bounds, Mixed-Cut Exclusions, and Odd-Field
   Symmetry Obstructions for 3x3 Matrix Multiplication"
Authors: Peiwei Wu, Qian Peng

Runs deterministically under `python3 -B -W error verify_all.py [--seed S]`.
"""
import argparse
import cmath
import json
import math
import os
import random
from fractions import Fraction


def rank_exact(M):
    """Exact rank of a matrix of Fractions over Q via row reduction."""
    A = [[Fraction(x) for x in row] for row in M]
    nrows, ncols = len(A), len(A[0])
    rk = 0
    for col in range(ncols):
        piv = None
        for r in range(rk, nrows):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        inv = Fraction(1, 1) / A[rk][col]
        A[rk] = [x * inv for x in A[rk]]
        for r in range(nrows):
            if r != rk and A[r][col] != 0:
                f = A[r][col]
                A[r] = [A[r][j] - f * A[rk][j] for j in range(ncols)]
        rk += 1
    return rk


def det3_exact(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def koszul_9x9(X, Y, Z):
    """Build 9x9 local Koszul matrix K(X, Y, Z) over Q."""
    M = [[Fraction(0) for _ in range(9)] for _ in range(9)]
    for i in range(3):
        for j in range(3):
            M[i][3 + j] = Z[i][j]
            M[i][6 + j] = -Y[i][j]
            M[3 + i][j] = -Z[i][j]
            M[3 + i][6 + j] = X[i][j]
            M[6 + i][j] = Y[i][j]
            M[6 + i][3 + j] = -X[i][j]
    return M


def poly_from_roots(roots):
    """Coefficients of prod_{r in roots} (z - r), low degree first."""
    c = [Fraction(1)]
    for r in roots:
        nc = [Fraction(0)] * (len(c) + 1)
        for i, val in enumerate(c):
            nc[i] -= val * r
            nc[i + 1] += val
        c = nc
    return c


def check_koszul_counterprofiles_and_hankel(seed):
    """Verify Vandermonde & all-invertible Koszul counterprofiles, mixed cut, and block-Hankel ranks."""
    # 1. Rank-1 Vandermonde counterprofile & full-rank good net
    f_v = poly_from_roots([1, 2, 3, 4, 5, 6])
    Xs = [[[f_v[i + 3 * j - l] if 0 <= i + 3 * j - l <= 6 else Fraction(0) for j in range(3)] for i in range(3)] for l in range(3)]
    assert rank_exact(koszul_9x9(*Xs)) == 8
    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    D3 = [[Fraction(i if i == j else 0) for j in range(3)] for i in range(3)]
    C3 = [[Fraction(1 if j == (i + 1) % 3 else 0) for j in range(3)] for i in range(3)]
    assert rank_exact(koszul_9x9(I3, D3, C3)) == 9

    # 2. All-invertible 19-point rank-3 counterprofile (t = 10..28)
    nodes = list(range(9))
    J = [nodes[3 * j:3 * j + 3] for j in range(3)]
    w = [Fraction(1, math.prod(h - k for k in nodes if k != h)) for h in nodes]

    def ell(j, k):
        return sum(w[h] * (h ** k) for h in J[j])

    X_basis = [[[ell(j, i + k) for j in range(3)] for i in range(3)] for k in range(9)]

    def a_mat(t):
        cols = []
        for js in J:
            h, i, j = js
            b, c = -(h + i + j), h * i + i * j + j * h
            fac = math.prod(t - k for k in nodes if k not in js)
            cols.append([Fraction(fac * (t * t + b * t + c)), Fraction(fac * (t + b)), Fraction(fac)])
        return [[cols[j][i] for j in range(3)] for i in range(3)]

    def dot3x3(A, B):
        return sum(A[i][j] * B[i][j] for i in range(3) for j in range(3))

    for t in range(10, 29):
        A = a_mat(t)
        assert det3_exact(A) != 0
        for k in range(9):
            assert dot3x3(A, X_basis[k]) == Fraction(t ** k)

    # Single 3x3 mixed cut C(P) has rank 9 -> 3*9 = 27 > 19
    C_mat = [[X_basis[r // 3 + 3 * (c // 3)][c % 3][r % 3] for c in range(9)] for r in range(9)]
    assert rank_exact(C_mat) == 9

    # Test 12 seeded random sextuples from 10..28 all satisfy det K == 0
    rng = random.Random(seed)
    all_ts = list(range(10, 29))
    for _ in range(12):
        six = sorted(rng.sample(all_ts, 6))
        f = poly_from_roots(six)
        net = []
        for l in range(3):
            M = [[sum(f[k] * X_basis[k + l][i][j] for k in range(7)) for j in range(3)] for i in range(3)]
            net.append(M)
        assert rank_exact(koszul_9x9(*net)) <= 8

    # Block-Hankel ranks across p = 0..8
    hr = []
    for p in range(9):
        H = [[X_basis[r // 3 + c // 3][c % 3][r % 3] for c in range(3 * (9 - p))] for r in range(3 * (p + 1))]
        hr.append(rank_exact(H))
    assert max(hr) >= 9 and hr == [3, 6, 9, 8, 7, 6, 5, 4, 3]
    return {"block_hankel_ranks": hr, "sextuples_checked": 12, "status": "PASS"}


def check_general_position_and_bad_pair():
    """Verify bad-pair unique witness, Castelnuovo bounds, Gale Vandermonde duality, and pi kernel."""
    def mat_mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    def E(r, c):
        return [[Fraction(1 if (i == r and j == c) else 0) for j in range(3)] for i in range(3)]

    def mat_add(A, B, s=1):
        return [[A[i][j] + s * B[i][j] for j in range(3)] for i in range(3)]

    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    U = [I3, E(0, 1), E(1, 2), E(2, 0)]
    V = [mat_add(E(0, 0), E(1, 1), -1), mat_add(E(1, 1), E(2, 2), -1), mat_add(mat_add(E(0, 1), E(1, 2)), E(2, 0))]
    prods = []
    for X in U:
        for Y in V:
            P = mat_mul(X, Y)
            assert P[0][0] + P[1][1] + P[2][2] == 0
            prods.append([P[i][j] for i in range(3) for j in range(3)])
    assert rank_exact(prods) == 8

    # Castelnuovo arithmetic genus bound pi(d, r) in P^6
    def castelnuovo(d, r):
        m = (d - 1) // (r - 1)
        eps = (d - 1) % (r - 1)
        return m * (m - 1) // 2 * (r - 1) + m * eps

    assert castelnuovo(15, 6) == 13 and castelnuovo(9, 6) == 3 and castelnuovo(8, 6) == 2

    # Scaled Vandermonde Gale duality (7x16 orthogonal to 9x16)
    ts = [Fraction(k) for k in range(1, 17)]
    ws = [Fraction(2 * k + 1) for k in range(1, 17)]
    dual_w = [Fraction(1, 1) / (ws[j] * math.prod(ts[j] - ts[k] for k in range(16) if k != j)) for j in range(16)]
    G7 = [[ws[j] * (ts[j] ** i) for j in range(16)] for i in range(7)]
    G9 = [[dual_w[j] * (ts[j] ** i) for j in range(16)] for i in range(9)]
    assert rank_exact(G7) == 7 and rank_exact(G9) == 9
    for r in range(7):
        for c in range(9):
            assert sum(G7[r][j] * G9[c][j] for j in range(16)) == 0

    # Exact kernel dimension of projection pi on M_3 x M_3 (81 -> rank 72, ker dim 9)
    P_rows = []
    for i in range(3):
        for j in range(3):
            for l in range(3):
                for k in range(3):
                    row = [Fraction(0)] * 81
                    idx = ((i * 3 + j) * 3 + l) * 3 + k
                    row[idx] += 1
                    if j == l:
                        for r in range(3):
                            col = ((i * 3 + r) * 3 + r) * 3 + k
                            row[col] -= Fraction(1, 3)
                    P_rows.append(row)
    rk_pi = rank_exact(P_rows)
    assert 81 - rk_pi == 9
    return {"bad_pair_dim": 8, "pi_kernel_dim": 81 - rk_pi, "status": "PASS"}


def check_odd_field_identities_and_weyl():
    """Verify A4 partial witness over F_3, Weyl-Heisenberg trace phases, and split-pencil identity."""
    # 1. Verify A4 partial witness over F_3 on DDD and all D, G_r, G_r blocks
    # 4-seed: S, S, S (S = sum e_r); 6-seed: (2*d_1 + e_0, f_0, e_0); 12-seed: (d_0+e_1, d_0+e_0, d_0+f_0)
    def make_m(entries):
        M = [[0] * 3 for _ in range(3)]
        for (i, j), v in entries.items():
            M[i][j] = v % 3
        return M

    def act_K(M, h):
        s = [2 if (h & 1) else 1, 2 if (h & 2) else 1, 1]
        return [[(M[i][j] * s[i] * s[j]) % 3 for j in range(3)] for i in range(3)]

    def act_eta(M, r):
        R = [[0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                R[(i + r) % 3][(j + r) % 3] = M[i][j]
        return R

    S = make_m({(0, 1): 1, (1, 2): 1, (2, 0): 1})
    A6 = make_m({(1, 1): 2, (0, 1): 1})
    B6 = make_m({(1, 0): 1})
    C6 = make_m({(0, 1): 1})
    A12 = make_m({(0, 0): 1, (1, 2): 1})
    B12 = make_m({(0, 0): 1, (0, 1): 1})
    C12 = make_m({(0, 0): 1, (1, 0): 1})

    T = [[[0] * 9 for _ in range(9)] for _ in range(9)]

    def add_term(A, B, C):
        for i in range(9):
            ai = A[i // 3][i % 3]
            if not ai:
                continue
            for j in range(9):
                bj = B[j // 3][j % 3]
                if not bj:
                    continue
                ab = (ai * bj) % 3
                for k in range(9):
                    ck = C[k // 3][k % 3]
                    if ck:
                        T[i][j][k] = (T[i][j][k] + ab * ck) % 3

    for h in range(4):
        add_term(act_K(S, h), act_K(S, h), act_K(S, h))
    for r in range(3):
        for h in (0, 1):
            add_term(act_eta(act_K(A6, h), r), act_eta(act_K(B6, h), r), act_eta(act_K(C6, h), r))
    for r in range(3):
        for h in range(4):
            add_term(act_eta(act_K(A12, h), r), act_eta(act_K(B12, h), r), act_eta(act_K(C12, h), r))

    # Check DDD and all three D, G_r, G_r blocks match M_cyc exactly!
    diag_idx = [0, 4, 8]
    gr_idx = [[1, 3], [5, 7], [6, 2]]
    for i in diag_idx:
        for j in diag_idx:
            for k in diag_idx:
                want = 1 if (i == j == k) else 0
                assert T[i][j][k] == want
    for r in range(3):
        for d in diag_idx:
            for p in gr_idx[r]:
                for q in gr_idx[r]:
                    ri, ci = d // 3, d % 3
                    rj, cj = p // 3, p % 3
                    rk, ck = q // 3, q % 3
                    want = 1 if (ci == rj and cj == rk and ck == ri) else 0
                    assert T[d][p][q] == want

    # 2. Verify Weyl-Heisenberg trace phases Tr(W_x W_y W_{-x-y}) = 3 * omega^{[x,y]/2}
    omega = cmath.exp(2j * math.pi / 3.0)
    S_c = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    D_c = [[1, 0, 0], [0, omega, 0], [0, 0, omega ** 2]]

    def cmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    def cpow(A, e):
        R = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
        for _ in range(e):
            R = cmul(R, A)
        return R

    W = {}
    pts = [(a, b) for a in range(3) for b in range(3)]
    for a, b in pts:
        sc = omega ** ((2 * a * b) % 3)
        M = cmul(cpow(S_c, a), cpow(D_c, b))
        W[(a, b)] = [[sc * M[i][j] for j in range(3)] for i in range(3)]
    max_w_err = 0.0
    for x in pts:
        for y in pts:
            z = ((-x[0] - y[0]) % 3, (-x[1] - y[1]) % 3)
            P = cmul(cmul(W[x], W[y]), W[z])
            tr = P[0][0] + P[1][1] + P[2][2]
            symp = (x[1] * y[0] - x[0] * y[1]) % 3
            pred = 3.0 * (omega ** ((2 * symp) % 3))
            max_w_err = max(max_w_err, abs(tr - pred))
    assert max_w_err < 1e-12

    # 3. Verify split-pencil 3->2 identity over F_p (p=3,5,7) for all s in F_p*
    for p in (3, 5, 7):
        inv2 = pow(2, p - 2, p)
        for s in range(1, p):
            invs = pow(s, p - 2, p)
            # Compare coefficients on 2x2x2 basis (u0,u1) x (v0,v1) x (w0,w1)
            lhs = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
            rhs = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
            # LHS: u0 v0 (w0 - w1) + u1 v1 (s^2 w0 - w1) + (u0+u1)(v0+v1) w1
            lhs[0][0][0] = (lhs[0][0][0] + 1) % p
            lhs[0][0][1] = (lhs[0][0][1] - 1) % p
            lhs[1][1][0] = (lhs[1][1][0] + s * s) % p
            lhs[1][1][1] = (lhs[1][1][1] - 1) % p
            for iu in (0, 1):
                for iv in (0, 1):
                    lhs[iu][iv][1] = (lhs[iu][iv][1] + 1) % p
            # RHS: 1/2 (u0+s u1)(v0+s v1)(w0+s^{-1} w1) + 1/2 (u0-s u1)(v0-s v1)(w0-s^{-1} w1)
            for sign in (1, p - 1):
                u_c = [1, (sign * s) % p]
                v_c = [1, (sign * s) % p]
                w_c = [1, (sign * invs) % p]
                for iu in (0, 1):
                    for iv in (0, 1):
                        for iw in (0, 1):
                            rhs[iu][iv][iw] = (rhs[iu][iv][iw] + inv2 * u_c[iu] * v_c[iv] * w_c[iw]) % p
            assert lhs == rhs
    return {"a4_partial_witness": "EXACT_DDD_AND_ALL_DG_BLOCKS", "weyl_max_err": max_w_err, "status": "PASS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = {
        "seed": args.seed,
        "koszul_and_hankel": check_koszul_counterprofiles_and_hankel(args.seed),
        "general_position_and_bad_pair": check_general_position_and_bad_pair(),
        "odd_field_identities_and_weyl": check_odd_field_identities_and_weyl(),
        "overall": "PASS",
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, sort_keys=True)
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
