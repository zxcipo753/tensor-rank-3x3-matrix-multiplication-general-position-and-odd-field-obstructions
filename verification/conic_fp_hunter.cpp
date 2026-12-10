#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using namespace std;

// Characteristic != 2 Conic-Rebasing (3<->3) + 4-Term Segre + Split-Pencil (3->2) + Flip + PLUS/REDUCE Hunter!
struct Term {
    array<uint8_t, 9> f[3];
};

static inline uint8_t addm(uint8_t a, uint8_t b, uint8_t p) { uint8_t s = a + b; return s >= p ? s - p : s; }
static inline uint8_t subm(uint8_t a, uint8_t b, uint8_t p) { return a >= b ? a - b : a + p - b; }
static inline uint8_t mulm(uint8_t a, uint8_t b, uint8_t p) { return (uint8_t)((a * b) % p); }
static inline uint8_t invm(uint8_t a, uint8_t p) {
    for (uint8_t x = 1; x < p; ++x) if ((a * x) % p == 1) return x;
    return 0;
}
static inline bool is_zero_vec(const array<uint8_t, 9>& v) {
    for (int i = 0; i < 9; ++i) if (v[i]) return false;
    return true;
}
static inline uint8_t prop_coeff(const array<uint8_t, 9>& u, const array<uint8_t, 9>& v, uint8_t p) {
    uint8_t c = 0;
    for (int i = 0; i < 9; ++i) {
        if (u[i] == 0 && v[i] == 0) continue;
        if (u[i] == 0 || v[i] == 0) return 0;
        uint8_t ci = mulm(u[i], invm(v[i], p), p);
        if (c == 0) c = ci;
        else if (c != ci) return 0;
    }
    return c;
}
static inline bool canonicalize_term(Term& t, uint8_t p) {
    uint8_t scale = 1;
    for (int m = 0; m < 2; ++m) {
        int nz = -1;
        for (int i = 0; i < 9; ++i) if (t.f[m][i]) { nz = i; break; }
        if (nz == -1) return false;
        uint8_t c = t.f[m][nz];
        if (c != 1) {
            uint8_t ic = invm(c, p);
            for (int i = 0; i < 9; ++i) t.f[m][i] = mulm(t.f[m][i], ic, p);
            scale = mulm(scale, c, p);
        }
    }
    if (is_zero_vec(t.f[2])) return false;
    if (scale != 1) for (int i = 0; i < 9; ++i) t.f[2][i] = mulm(t.f[2][i], scale, p);
    return true;
}

bool verify_tensor(const vector<Term>& S, uint8_t p) {
    uint8_t T[9][9][9] = {};
    for (const auto& t : S) {
        for (int i = 0; i < 9; ++i) {
            if (!t.f[0][i]) continue;
            for (int j = 0; j < 9; ++j) {
                uint8_t ab = mulm(t.f[0][i], t.f[1][j], p);
                if (!ab) continue;
                for (int k = 0; k < 9; ++k)
                    if (t.f[2][k]) T[i][j][k] = (uint8_t)((T[i][j][k] + ab * t.f[2][k]) % p);
            }
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                T[3*i+j][3*j+k][3*i+k] = subm(T[3*i+j][3*j+k][3*i+k], 1, p);
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            for (int k = 0; k < 9; ++k)
                if (T[i][j][k] != 0) return false;
    return true;
}

bool reduce_scheme(vector<Term>& S, uint8_t p) {
    bool changed = false;
    while (true) {
        bool step = false;
        for (int i = (int)S.size() - 1; i >= 0; --i) {
            if (!canonicalize_term(S[i], p)) {
                S.erase(S.begin() + i);
                step = true; changed = true;
            }
        }
        int R = (int)S.size();
        for (int i = 0; i < R && !step; ++i) {
            for (int j = i + 1; j < R && !step; ++j) {
                uint8_t c0 = prop_coeff(S[i].f[0], S[j].f[0], p);
                uint8_t c1 = prop_coeff(S[i].f[1], S[j].f[1], p);
                uint8_t c2 = prop_coeff(S[i].f[2], S[j].f[2], p);
                if (c0 && c1) {
                    uint8_t sc = mulm(c0, c1, p);
                    for (int k = 0; k < 9; ++k) S[j].f[2][k] = addm(mulm(sc, S[i].f[2][k], p), S[j].f[2][k], p);
                    S.erase(S.begin() + i); step = true; changed = true;
                } else if (c0 && c2) {
                    uint8_t sc = mulm(c0, c2, p);
                    for (int k = 0; k < 9; ++k) S[j].f[1][k] = addm(mulm(sc, S[i].f[1][k], p), S[j].f[1][k], p);
                    S.erase(S.begin() + i); step = true; changed = true;
                } else if (c1 && c2) {
                    uint8_t sc = mulm(c1, c2, p);
                    for (int k = 0; k < 9; ++k) S[j].f[0][k] = addm(mulm(sc, S[i].f[0][k], p), S[j].f[0][k], p);
                    S.erase(S.begin() + i); step = true; changed = true;
                }
            }
        }
        if (!step) break;
    }
    return changed;
}

// Express 3 vectors v0, v1, v2 in a 2D basis (e0, e1) if they span dim EXACTLY 2!
// Returns true iff dim == 2; fills e0=v0, e1=first non-prop vector, and coords c[l][0..1] s.t. v_l = c[l][0]*e0 + c[l][1]*e1.
bool fit_2d(const array<uint8_t,9>& v0, const array<uint8_t,9>& v1, const array<uint8_t,9>& v2, uint8_t p,
            array<uint8_t,9>& e0, array<uint8_t,9>& e1, uint8_t c[3][2]) {
    e0 = v0;
    const array<uint8_t,9>* vs[3] = {&v0, &v1, &v2};
    int second = -1;
    if (!prop_coeff(v0, v1, p)) second = 1;
    else if (!prop_coeff(v0, v2, p)) second = 2;
    else return false; // dim <= 1
    e1 = *vs[second];
    // Find 2 pivot coords for (e0, e1)
    int c1 = -1, c2 = -1;
    uint8_t det = 0;
    for (int a = 0; a < 9 && !det; ++a) {
        if (!e0[a] && !e1[a]) continue;
        for (int b = a + 1; b < 9 && !det; ++b) {
            uint8_t d = subm(mulm(e0[a], e1[b], p), mulm(e0[b], e1[a], p), p);
            if (d) { c1 = a; c2 = b; det = d; }
        }
    }
    if (!det) return false;
    uint8_t idet = invm(det, p);
    for (int l = 0; l < 3; ++l) {
        const auto& v = *vs[l];
        uint8_t y1 = v[c1], y2 = v[c2];
        uint8_t a = mulm(subm(mulm(e1[c2], y1, p), mulm(e1[c1], y2, p), p), idet, p);
        uint8_t b = mulm(subm(mulm(e0[c1], y2, p), mulm(e0[c2], y1, p), p), idet, p);
        for (int i = 0; i < 9; ++i) {
            if (addm(mulm(a, e0[i], p), mulm(b, e1[i], p), p) != v[i]) return false;
        }
        c[l][0] = a; c[l][1] = b;
    }
    return true;
}

// Invert 3x3 matrix M over F_p. Returns false if singular.
bool inv3x3(const uint8_t M[3][3], uint8_t inv[3][3], uint8_t p) {
    uint8_t A[3][6];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            A[i][j] = M[i][j];
            A[i][j+3] = (i == j) ? 1 : 0;
        }
    for (int col = 0; col < 3; ++col) {
        int piv = -1;
        for (int r = col; r < 3; ++r) if (A[r][col]) { piv = r; break; }
        if (piv == -1) return false;
        if (piv != col) for (int j = 0; j < 6; ++j) swap(A[col][j], A[piv][j]);
        uint8_t iv = invm(A[col][col], p);
        for (int j = 0; j < 6; ++j) A[col][j] = mulm(A[col][j], iv, p);
        for (int r = 0; r < 3; ++r) {
            if (r == col || !A[r][col]) continue;
            uint8_t f = A[r][col];
            for (int j = 0; j < 6; ++j) A[r][j] = subm(A[r][j], mulm(f, A[col][j], p), p);
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            inv[i][j] = A[i][j+3];
    return true;
}

// Attempt a Conic Rebasing (3<->3) move on a random valid triple (i, j, k) and modes (m0, m1, m2)!
// ALSO detects if the 3 matrices D_l only span dim <= 2 -> IMMEDIATE 3->2 COLLAPSE!!
bool try_conic_rebase_or_collapse(vector<Term>& S, uint8_t p, mt19937_64& rng, bool& collapsed) {
    collapsed = false;
    int R = (int)S.size();
    struct Cand { int i, j, k, m0, m1, m2; };
    vector<Cand> cands;
    // Scan for triples spanning dim 2 in m0 AND dim 2 in m1 (fast: check all pairs/triples on a random mode ordering)
    int m0 = rng() % 3;
    int m1 = (m0 + 1 + (rng() % 2)) % 3;
    int m2 = 3 - m0 - m1;

    // Group pairs? Even simpler: for R <= 25, 25*24*23/6 = 2300 triples — ultra fast!
    // Pre-filter: find pairs (i,j) then check k in span(i,j) in mode m0 AND mode m1!
    for (int i = 0; i < R; ++i) {
        for (int j = i + 1; j < R; ++j) {
            if (prop_coeff(S[i].f[m0], S[j].f[m0], p)) continue;
            // pivots for m0
            int c1 = -1, c2 = -1; uint8_t det0 = 0;
            for (int a = 0; a < 9 && !det0; ++a) {
                if (!S[i].f[m0][a] && !S[j].f[m0][a]) continue;
                for (int b = a + 1; b < 9 && !det0; ++b) {
                    uint8_t d = subm(mulm(S[i].f[m0][a], S[j].f[m0][b], p), mulm(S[i].f[m0][b], S[j].f[m0][a], p), p);
                    if (d) { c1 = a; c2 = b; det0 = d; }
                }
            }
            if (!det0) continue;
            uint8_t id0 = invm(det0, p);
            for (int k = j + 1; k < R; ++k) {
                // Quick check if S[k].f[m0] in span(S[i].f[m0], S[j].f[m0])
                uint8_t y1 = S[k].f[m0][c1], y2 = S[k].f[m0][c2];
                uint8_t a = mulm(subm(mulm(S[j].f[m0][c2], y1, p), mulm(S[j].f[m0][c1], y2, p), p), id0, p);
                uint8_t b = mulm(subm(mulm(S[i].f[m0][c1], y2, p), mulm(S[i].f[m0][c2], y1, p), p), id0, p);
                bool ok0 = true;
                for (int t = 0; t < 9; ++t)
                    if (addm(mulm(a, S[i].f[m0][t], p), mulm(b, S[j].f[m0][t], p), p) != S[k].f[m0][t]) { ok0 = false; break; }
                if (!ok0) continue;
                // Check dim 2 in m1!
                array<uint8_t,9> f0, f1; uint8_t cb[3][2];
                if (fit_2d(S[i].f[m1], S[j].f[m1], S[k].f[m1], p, f0, f1, cb)) {
                    cands.push_back({i, j, k, m0, m1, m2});
                }
            }
        }
    }
    if (cands.empty()) return false;
    shuffle(cands.begin(), cands.end(), rng);
    for (const auto& cd : cands) {
        array<uint8_t,9> e0, e1, f0, f1;
        uint8_t ca[3][2], cb[3][2];
        if (!fit_2d(S[cd.i].f[m0], S[cd.j].f[m0], S[cd.k].f[m0], p, e0, e1, ca)) continue;
        if (!fit_2d(S[cd.i].f[m1], S[cd.j].f[m1], S[cd.k].f[m1], p, f0, f1, cb)) continue;
        // Build 3x4 matrix of D_l = ca[l] * cb[l]^T flattened as [00, 01, 10, 11]
        uint8_t D[3][4];
        for (int l = 0; l < 3; ++l) {
            D[l][0] = mulm(ca[l][0], cb[l][0], p);
            D[l][1] = mulm(ca[l][0], cb[l][1], p);
            D[l][2] = mulm(ca[l][1], cb[l][0], p);
            D[l][3] = mulm(ca[l][1], cb[l][1], p);
        }
        // Compute right nullspace of 3x4 matrix D -> normal H = [h00, h01, h10, h11]
        uint8_t A[3][4];
        memcpy(A, D, sizeof(D));
        int piv_col[3] = {-1, -1, -1};
        int rank = 0;
        for (int col = 0; col < 4 && rank < 3; ++col) {
            int piv = -1;
            for (int r = rank; r < 3; ++r) if (A[r][col]) { piv = r; break; }
            if (piv == -1) continue;
            if (piv != rank) for (int j = 0; j < 4; ++j) swap(A[rank][j], A[piv][j]);
            uint8_t iv = invm(A[rank][col], p);
            for (int j = 0; j < 4; ++j) A[rank][j] = mulm(A[rank][j], iv, p);
            for (int r = 0; r < 3; ++r) {
                if (r == rank || !A[r][col]) continue;
                uint8_t f = A[r][col];
                for (int j = 0; j < 4; ++j) A[r][j] = subm(A[r][j], mulm(f, A[rank][j], p), p);
            }
            piv_col[rank++] = col;
        }
        if (rank < 3) {
            // D_0, D_1, D_2 are linearly dependent -> 3-term subtensor has rank <= 2!
            // Express D_2 (or dependent one) in terms of 2 independent D's and merge!
            // Re-run via simple elimination of the dependent row:
            // Find coefficients l0, l1, l2 not all 0 s.t. l0 D0 + l1 D1 + l2 D2 = 0
            // Actually simplest: check if D2 = x*D0 + y*D1 (or D1 = x*D0) -> immediately drop 1 term!
            for (int drop = 2; drop >= 0; --drop) {
                int o1 = (drop + 1) % 3, o2 = (drop + 2) % 3;
                // Check if D[drop] in span(D[o1], D[o2])
                for (uint8_t x = 0; x < p; ++x)
                    for (uint8_t y = 0; y < p; ++y) {
                        bool eq = true;
                        for (int q = 0; q < 4; ++q)
                            if (addm(mulm(x, D[o1][q], p), mulm(y, D[o2][q], p), p) != D[drop][q]) { eq = false; break; }
                        if (eq) {
                            int idxs[3] = {cd.i, cd.j, cd.k};
                            for (int t = 0; t < 9; ++t) {
                                S[idxs[o1]].f[m2][t] = addm(S[idxs[o1]].f[m2][t], mulm(x, S[idxs[drop]].f[m2][t], p), p);
                                S[idxs[o2]].f[m2][t] = addm(S[idxs[o2]].f[m2][t], mulm(y, S[idxs[drop]].f[m2][t], p), p);
                            }
                            S.erase(S.begin() + idxs[drop]);
                            reduce_scheme(S, p);
                            collapsed = true;
                            return true;
                        }
                    }
            }
            continue;
        }
        // rank == 3: find the unique free column -> normal vector H = [h00, h01, h10, h11]
        bool is_piv[4] = {};
        for (int r = 0; r < 3; ++r) is_piv[piv_col[r]] = true;
        int fcol = 0;
        for (int c = 0; c < 4; ++c) if (!is_piv[c]) fcol = c;
        uint8_t H[4] = {};
        H[fcol] = 1;
        for (int r = 0; r < 3; ++r) H[piv_col[r]] = subm(0, A[r][fcol], p);
        // Check det(H) = h00*h11 - h01*h10 != 0 (smooth plane conic!)
        uint8_t detH = subm(mulm(H[0], H[3], p), mulm(H[1], H[2], p), p);
        if (!detH) continue;

        // Generate all p+1 projective points [a] in P^1(F_p) and b = J H^T a!
        // H = [[h00, h01], [h10, h11]] => H^T a = [h00*a0 + h10*a1, h01*a0 + h11*a1]
        // J = [[0, -1], [1, 0]] => b = [-(h01*a0 + h11*a1), h00*a0 + h10*a1]
        // Verify: a^T H b = a0*(h00*b0 + h01*b1) + a1*(h10*b0 + h11*b1) = (H^T a)^T J (H^T a) = 0! EXACT!
        struct ConicPt { uint8_t a[2], b[2], d[4]; };
        vector<ConicPt> pts;
        auto add_pt = [&](uint8_t a0, uint8_t a1) {
            uint8_t t0 = addm(mulm(H[0], a0, p), mulm(H[2], a1, p), p);
            uint8_t t1 = addm(mulm(H[1], a0, p), mulm(H[3], a1, p), p);
            uint8_t b0 = subm(0, t1, p);
            uint8_t b1 = t0;
            ConicPt cp;
            cp.a[0] = a0; cp.a[1] = a1; cp.b[0] = b0; cp.b[1] = b1;
            cp.d[0] = mulm(a0, b0, p); cp.d[1] = mulm(a0, b1, p);
            cp.d[2] = mulm(a1, b0, p); cp.d[3] = mulm(a1, b1, p);
            pts.push_back(cp);
        };
        add_pt(0, 1);
        for (uint8_t x = 0; x < p; ++x) add_pt(1, x);
        // Pick 3 distinct points from pts uniformly at random!
        int npts = (int)pts.size();
        int p1 = rng() % npts;
        int p2 = rng() % (npts - 1); if (p2 >= p1) ++p2;
        int p3 = rng() % (npts - 2);
        int lo = min(p1, p2), hi = max(p1, p2);
        if (p3 >= lo) ++p3;
        if (p3 >= hi) ++p3;
        int chosen[3] = {p1, p2, p3};

        // Express D'_m = sum_l D_l U_{l,m} using the 3 pivot columns piv_col[0..2]!
        uint8_t Dpiv[3][3], DpivInv[3][3];
        for (int l = 0; l < 3; ++l)
            for (int r = 0; r < 3; ++r)
                Dpiv[r][l] = D[l][piv_col[r]]; // column l is D_l at piv_col
        if (!inv3x3(Dpiv, DpivInv, p)) continue;
        // U_{l, m} = sum_r DpivInv[l][r] * pts[chosen[m]].d[piv_col[r]]
        uint8_t U[3][3], Uinv[3][3];
        for (int m = 0; m < 3; ++m)
            for (int l = 0; l < 3; ++l) {
                uint8_t s = 0;
                for (int r = 0; r < 3; ++r)
                    s = addm(s, mulm(DpivInv[l][r], pts[chosen[m]].d[piv_col[r]], p), p);
                U[l][m] = s;
            }
        if (!inv3x3(U, Uinv, p)) continue;

        // Replace terms (cd.i, cd.j, cd.k) with new conic triple!
        int idxs[3] = {cd.i, cd.j, cd.k};
        array<uint8_t,9> old_c[3] = {S[cd.i].f[m2], S[cd.j].f[m2], S[cd.k].f[m2]};
        for (int m = 0; m < 3; ++m) {
            const auto& cp = pts[chosen[m]];
            for (int t = 0; t < 9; ++t) {
                S[idxs[m]].f[m0][t] = addm(mulm(cp.a[0], e0[t], p), mulm(cp.a[1], e1[t], p), p);
                S[idxs[m]].f[m1][t] = addm(mulm(cp.b[0], f0[t], p), mulm(cp.b[1], f1[t], p), p);
                uint8_t cv = 0;
                for (int l = 0; l < 3; ++l) cv = addm(cv, mulm(Uinv[m][l], old_c[l][t], p), p);
                S[idxs[m]].f[m2][t] = cv;
            }
        }
        reduce_scheme(S, p);
        return true;
    }
    return false;
}

// Split-pencil collapse (3 -> 2): checks any triple spanning dim 2 in mode m for rank-2 pencil collapse!
bool extract_rank1(const uint8_t M[9][9], uint8_t p, array<uint8_t, 9>& u, array<uint8_t, 9>& v) {
    int pr = -1, pc = -1;
    for (int i = 0; i < 9 && pr == -1; ++i)
        for (int j = 0; j < 9; ++j)
            if (M[i][j]) { pr = i; pc = j; break; }
    if (pr == -1) { u.fill(0); v.fill(0); return true; }
    uint8_t invp = invm(M[pr][pc], p);
    for (int i = 0; i < 9; ++i) u[i] = mulm(M[i][pc], invp, p);
    for (int j = 0; j < 9; ++j) v[j] = M[pr][j];
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            if (mulm(u[i], v[j], p) != M[i][j]) return false;
    return true;
}

bool check_split_pencil_3to2(vector<Term>& S, uint8_t p) {
    int R = (int)S.size();
    for (int m = 0; m < 3; ++m) {
        int m1 = (m + 1) % 3, m2 = (m + 2) % 3;
        for (int i = 0; i < R; ++i) {
            for (int j = i + 1; j < R; ++j) {
                if (prop_coeff(S[i].f[m], S[j].f[m], p)) continue;
                int c1 = -1, c2 = -1; uint8_t det = 0;
                for (int a = 0; a < 9 && !det; ++a) {
                    if (!S[i].f[m][a] && !S[j].f[m][a]) continue;
                    for (int b = a + 1; b < 9 && !det; ++b) {
                        uint8_t d = subm(mulm(S[i].f[m][a], S[j].f[m][b], p), mulm(S[i].f[m][b], S[j].f[m][a], p), p);
                        if (d) { c1 = a; c2 = b; det = d; }
                    }
                }
                if (!det) continue;
                uint8_t idet = invm(det, p);
                for (int k = j + 1; k < R; ++k) {
                    uint8_t y1 = S[k].f[m][c1], y2 = S[k].f[m][c2];
                    uint8_t alpha = mulm(subm(mulm(S[j].f[m][c2], y1, p), mulm(S[j].f[m][c1], y2, p), p), idet, p);
                    uint8_t beta  = mulm(subm(mulm(S[i].f[m][c1], y2, p), mulm(S[i].f[m][c2], y1, p), p), idet, p);
                    if (!alpha || !beta) continue;
                    bool dep = true;
                    for (int t = 0; t < 9; ++t)
                        if (addm(mulm(alpha, S[i].f[m][t], p), mulm(beta, S[j].f[m][t], p), p) != S[k].f[m][t]) { dep = false; break; }
                    if (!dep) continue;
                    uint8_t M1[9][9], M2[9][9], M[9][9];
                    for (int r = 0; r < 9; ++r)
                        for (int c = 0; c < 9; ++c) {
                            M1[r][c] = addm(mulm(S[i].f[m1][r], S[i].f[m2][c], p), mulm(alpha, mulm(S[k].f[m1][r], S[k].f[m2][c], p), p), p);
                            M2[r][c] = addm(mulm(S[j].f[m1][r], S[j].f[m2][c], p), mulm(beta, mulm(S[k].f[m1][r], S[k].f[m2][c], p), p), p);
                        }
                    struct R1Sol { uint8_t l1, l2; array<uint8_t, 9> u, v; };
                    vector<R1Sol> sols;
                    array<uint8_t, 9> tu, tv;
                    if (extract_rank1(M2, p, tu, tv)) sols.push_back({0, 1, tu, tv});
                    for (uint8_t mu = 0; mu < p; ++mu) {
                        for (int r = 0; r < 9; ++r)
                            for (int c = 0; c < 9; ++c)
                                M[r][c] = addm(M1[r][c], mulm(mu, M2[r][c], p), p);
                        if (extract_rank1(M, p, tu, tv)) {
                            sols.push_back({1, mu, tu, tv});
                            if (sols.size() >= 2) break;
                        }
                    }
                    if (sols.size() >= 2) {
                        uint8_t L1 = sols[0].l1, L2 = sols[0].l2, K1 = sols[1].l1, K2 = sols[1].l2;
                        uint8_t id2 = invm(subm(mulm(L1, K2, p), mulm(L2, K1, p), p), p);
                        uint8_t c11 = mulm(K2, id2, p), c12 = mulm(subm(0, L2, p), id2, p);
                        uint8_t c21 = mulm(subm(0, K1, p), id2, p), c22 = mulm(L1, id2, p);
                        Term t1, t2;
                        for (int t = 0; t < 9; ++t) {
                            t1.f[m][t] = addm(mulm(c11, S[i].f[m][t], p), mulm(c21, S[j].f[m][t], p), p);
                            t2.f[m][t] = addm(mulm(c12, S[i].f[m][t], p), mulm(c22, S[j].f[m][t], p), p);
                        }
                        t1.f[m1] = sols[0].u; t1.f[m2] = sols[0].v;
                        t2.f[m1] = sols[1].u; t2.f[m2] = sols[1].v;
                        S[i] = t1; S[j] = t2;
                        S.erase(S.begin() + k);
                        reduce_scheme(S, p);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

vector<Term> load_laderman(uint8_t p) {
    const char* raw_u[23] = {
        "+0+1+2-3-4-7-8", "+0-3", "+4", "-0+3+4", "+3+4", "+0",
        "-0+6+7", "-0+6", "+6+7", "+0+1+2-4-5-6-7", "+7", "-2+7+8",
        "+2-8", "+2", "+7+8", "-2+4+5", "+2-5", "+4+5", "+1", "+5", "+3", "+6", "+8"
    };
    const char* raw_v[23] = {
        "+4", "-1+4", "-0+1+3-4-5-6+8", "+0-1+4", "-0+1", "+0",
        "+0-2+5", "+2-5", "-0+2", "+5", "-0+2+3-4-5-6+7", "+4+6-7",
        "+4-7", "+6", "-6+7", "+5+6-8", "+5-8", "-6+8", "+3", "+7", "+2", "+1", "+8"
    };
    vector<vector<int>> c_terms = {
        {6,14,19}, {1,4,5,6,12,14,15}, {6,7,9,10,14,16,18},
        {2,3,4,6,14,16,17}, {2,4,5,6,20}, {14,16,17,18,21},
        {6,7,8,11,12,13,14}, {12,13,14,15,22}, {6,7,8,9,23}
    };
    vector<Term> S(23);
    for (int r = 0; r < 23; ++r) {
        S[r].f[0].fill(0); S[r].f[1].fill(0); S[r].f[2].fill(0);
        for (int s = 0; raw_u[r][s]; s += 2) {
            uint8_t val = (raw_u[r][s] == '+') ? 1 : (p - 1);
            S[r].f[0][raw_u[r][s+1] - '0'] = addm(S[r].f[0][raw_u[r][s+1] - '0'], val, p);
        }
        for (int s = 0; raw_v[r][s]; s += 2) {
            uint8_t val = (raw_v[r][s] == '+') ? 1 : (p - 1);
            S[r].f[1][raw_v[r][s+1] - '0'] = addm(S[r].f[1][raw_v[r][s+1] - '0'], val, p);
        }
    }
    for (int idx = 0; idx < 9; ++idx)
        for (int m1 : c_terms[idx]) S[m1 - 1].f[2][idx] = addm(S[m1 - 1].f[2][idx], 1, p);
    for (auto& t : S) canonicalize_term(t, p);
    return S;
}

atomic<bool> found_22{false};
atomic<uint64_t> tot_flips{0}, tot_conics{0}, tot_plus{0}, tot_r23_states{0};

void worker(int tid, uint8_t p, int secs, const string& out_prefix) {
    mt19937_64 rng(0xdeadbeef12345678ULL ^ (tid * 1000003ULL) ^ (p * 313ULL));
    vector<Term> base = load_laderman(p);
    auto t0 = chrono::steady_clock::now();
    struct Flip { int i, j, m; uint8_t c; };
    vector<Flip> flips;
    flips.reserve(512);
    uint64_t lf = 0, lc = 0, lp = 0, lr23 = 0;

    while (!found_22.load(memory_order_relaxed)) {
        if (chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - t0).count() >= secs) break;
        vector<Term> S = base;
        // (Keep exact Laderman mode order so verify_tensor matches <3,3,3> exactly!)
        // Stay mostly at rank 23! Only PLUS to 24 occasionally, and aggressively try conic rebasing & split-pencil!
        int steps_at_24 = 0;
        for (int step = 0; step < 8000 && !found_22.load(memory_order_relaxed); ++step) {
            int R = (int)S.size();
            if (R <= 23) { ++lr23; steps_at_24 = 0; }
            else {
                ++steps_at_24;
                if (steps_at_24 > 300) break; // restart if stuck at 24+
            }

            // 1. With 15% probability at R==23, try Conic Rebasing (3<->3)!
            if (R <= 24 && (rng() % 7 == 0)) {
                bool col = false;
                if (try_conic_rebase_or_collapse(S, p, rng, col)) {
                    ++lc;
                    if (col && (int)S.size() <= 22) goto check_win;
                    if ((int)S.size() <= 23 && check_split_pencil_3to2(S, p)) goto check_win;
                    continue;
                }
            }
            // 2. Standard 2-term flip
            flips.clear();
            R = (int)S.size();
            for (int i = 0; i < R; ++i)
                for (int j = i + 1; j < R; ++j)
                    for (int m = 0; m < 3; ++m) {
                        uint8_t c = prop_coeff(S[i].f[m], S[j].f[m], p);
                        if (c) flips.push_back({i, j, m, c});
                    }
            if (!flips.empty() && !(R == 23 && (rng() % 180 == 0))) {
                const Flip& fl = flips[rng() % flips.size()];
                int m1 = (fl.m + 1 + (rng() % 2)) % 3, m2 = 3 - fl.m - m1;
                uint8_t lam = 1 + (rng() % (p - 1));
                uint8_t clam = mulm(fl.c, lam, p);
                for (int k = 0; k < 9; ++k) {
                    S[fl.i].f[m1][k] = addm(S[fl.i].f[m1][k], mulm(lam, S[fl.j].f[m1][k], p), p);
                    S[fl.j].f[m2][k] = subm(S[fl.j].f[m2][k], mulm(clam, S[fl.i].f[m2][k], p), p);
                }
                ++lf;
                reduce_scheme(S, p);
            } else if (R == 23) {
                // PLUS 23 -> 24
                int i = rng() % R;
                int j = rng() % (R - 1); if (j >= i) ++j;
                int m1 = rng() % 3, m2 = (m1 + 1 + (rng() % 2)) % 3, m3 = 3 - m1 - m2;
                uint8_t a = 1 + (rng() % (p - 1));
                Term tnew;
                tnew.f[m1] = S[j].f[m1];
                for (int k = 0; k < 9; ++k) {
                    tnew.f[m2][k] = mulm(a, S[i].f[m2][k], p);
                    tnew.f[m3][k] = subm(S[j].f[m3][k], S[i].f[m3][k], p);
                    S[i].f[m1][k] = addm(S[i].f[m1][k], mulm(a, S[j].f[m1][k], p), p);
                    S[j].f[m2][k] = subm(S[j].f[m2][k], mulm(a, S[i].f[m2][k], p), p);
                }
                S.push_back(tnew);
                reduce_scheme(S, p);
                ++lp;
            } else {
                break;
            }
            if ((int)S.size() <= 23 && (step % 25 == 0)) {
                check_split_pencil_3to2(S, p);
            }
        check_win:
            if ((int)S.size() <= 22) {
                if (verify_tensor(S, p)) {
                    found_22.store(true);
                    string path = out_prefix + "_CONIC_FOUND_RANK" + to_string(S.size()) + "_p" + to_string((int)p) + ".txt";
                    ofstream f(path);
                    f << "p=" << (int)p << " rank=" << S.size() << "\n";
                    for (size_t r = 0; r < S.size(); ++r) {
                        f << "Term " << r << ":";
                        for (int m = 0; m < 3; ++m) {
                            f << " [";
                            for (int q = 0; q < 9; ++q) f << (int)S[r].f[m][q] << (q<8?",":"");
                            f << "]";
                        }
                        f << "\n";
                    }
                    cerr << "\n!!! CONIC BREAKTHROUGH FOUND !!! p=" << (int)p << " RANK=" << S.size() << " -> " << path << endl;
                    break;
                } else {
                    cerr << "BUG: Conic move broke tensor equality!" << endl;
                    found_22.store(true);
                    break;
                }
            }
        }
        // Periodic sanity check on first path of tid 0
        if (tid == 0 && lf < 5000 && !verify_tensor(S, p)) {
            cerr << "SANITY BUG on tid 0!" << endl;
            return;
        }
    }
    tot_flips += lf; tot_conics += lc; tot_plus += lp; tot_r23_states += lr23;
}

int main(int argc, char** argv) {
    uint8_t p = (argc > 1) ? (uint8_t)atoi(argv[1]) : 3;
    int secs = (argc > 2) ? atoi(argv[2]) : 25;
    int nthreads = (argc > 3) ? atoi(argv[3]) : 8;
    string out_prefix = "./conic";

    // Self-test conic rebasing preserves exact tensor!
    {
        auto S = load_laderman(p);
        mt19937_64 trng(42);
        int ok_conics = 0;
        for (int s = 0; s < 500; ++s) {
            bool col = false;
            if (try_conic_rebase_or_collapse(S, p, trng, col)) {
                ++ok_conics;
                if (!verify_tensor(S, p)) {
                    cerr << "SELF-TEST FAILED after conic rebase!" << endl;
                    return 2;
                }
            } else {
                // do one flip
                int R = S.size();
                for (int i = 0; i < R; ++i)
                    for (int j = i + 1; j < R; ++j)
                        for (int m = 0; m < 3; ++m) {
                            uint8_t c = prop_coeff(S[i].f[m], S[j].f[m], p);
                            if (c && (trng() % 5 == 0)) {
                                int m1 = (m+1)%3, m2 = (m+2)%3;
                                for (int k = 0; k < 9; ++k) {
                                    S[i].f[m1][k] = addm(S[i].f[m1][k], S[j].f[m1][k], p);
                                    S[j].f[m2][k] = subm(S[j].f[m2][k], mulm(c, S[i].f[m2][k], p), p);
                                }
                                reduce_scheme(S, p);
                                goto done_f;
                            }
                        }
                done_f:;
            }
        }
        cout << "Self-test PASSED for p=" << (int)p << " (" << ok_conics << " exact conic rebasings verified against 729-entry <3,3,3>!)" << endl;
    }

    vector<thread> ts;
    for (int i = 0; i < nthreads; ++i) ts.emplace_back(worker, i, p, secs, out_prefix);
    for (auto& t : ts) t.join();
    cout << "Done p=" << (int)p << " r23_states=" << tot_r23_states.load()
         << " flips=" << tot_flips.load()
         << " conic_rebasings=" << tot_conics.load()
         << " plus=" << tot_plus.load()
         << " found_22=" << found_22.load() << endl;
    return 0;
}
