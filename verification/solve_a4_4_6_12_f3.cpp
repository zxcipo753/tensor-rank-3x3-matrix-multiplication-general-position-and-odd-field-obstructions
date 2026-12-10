#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>

using namespace std;

// Exact exhaustive pivot-join solver for A_4 = K x| <eta> (4 + 6 + 12) rank-22 ansatz over F_3!
// Indexing: d_i = E_{ii} (i=0,1,2), e_r = E_{r, (r+1)%3}, f_r = E_{(r+1)%3, r}, G_r = span{e_r, f_r}.
// eta(E_{ij}) = E_{(i+1)%3, (j+1)%3} -> rotates d_0->d_1->d_2 and G_0->G_1->G_2!
// Formula (6) mod 3 (n_4 = 4 = 1, n_6 = 2, n_12 = 4 = 1):
//   t_4 + 2 * sum_{r=0}^2 eta^r t_6 + sum_{r=0}^2 eta^r t_12  projected to zero-sum grade blocks.
// Note: in M_cyc = sum_{i,j,k} E_{ij} x E_{jk} x E_{ki}:
//   DDD block: sum_i d_i^3 (modulo eta, 9 independent coords: (0,0,0), (0,0,1), (0,0,2), (0,1,0), (0,2,0), (0,1,1), (0,2,2), (0,1,2), (0,2,1))!
//   Wait: (0,j,k) for ALL 9 pairs (j,k) in {0,1,2}^2 are exact orbit reps of {0,1,2}^3 under eta: (i,j,k)->(i+1,j+1,k+1)!

static inline uint8_t add3(uint8_t a, uint8_t b) { uint8_t s = a + b; return s >= 3 ? s - 3 : s; }
static inline uint8_t sub3(uint8_t a, uint8_t b) { return a >= b ? a - b : a + 3 - b; }
static inline uint8_t mul3(uint8_t a, uint8_t b) { return (uint8_t)((a * b) % 3); }

// Pack DDD block of sum_{r=0}^2 eta^r (a x b x c) * mult (9 orbit reps (0, j, k)) into base-3 int (0..19682)
static inline uint32_t pack_ddd(const array<uint8_t,3>& a, const array<uint8_t,3>& b, const array<uint8_t,3>& c, uint8_t mult) {
    uint32_t key = 0;
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) {
            uint8_t v = 0;
            for (int r = 0; r < 3; ++r) {
                int i0 = (3 - r) % 3, j0 = (j + 3 - r) % 3, k0 = (k + 3 - r) % 3;
                v = (v + a[i0] * b[j0] * c[k0]) % 3;
            }
            key = key * 3 + mul3(v, mult);
        }
    return key;
}

static inline uint32_t add_k(uint32_t x, uint32_t y, int len) {
    uint32_t r = 0, p = 1;
    for (int t = 0; t < len; ++t) { r += ((x % 3 + y % 3) % 3) * p; x /= 3; y /= 3; p *= 3; }
    return r;
}
static inline uint32_t sub_k(uint32_t x, uint32_t y, int len) {
    uint32_t r = 0, p = 1;
    for (int t = 0; t < len; ++t) { r += ((x % 3 + 3 - y % 3) % 3) * p; x /= 3; y /= 3; p *= 3; }
    return r;
}

// Target DDD: only (0,0,0) is 1, all other 8 reps (0,j,k) are 0 -> 1 * 3^8 = 6561!
// Wait: t_4's diagonal part is lambda * I^3 -> contributes lambda to ALL 9 reps!
// Wait: pack_ddd of (1,1,1),(1,1,1),(1,1,1) is 3*1 == 0 mod 3!!
// Wait: t_4 is NOT summed over eta! t_4 is ALREADY eta-invariant, so it contributes c4 * (1,1,1)^3 ONCE (not 3 times!)!
// Let's double check! t_4 = 4 * (A4 x B4 x C4) = 1 * (A4 x B4 x C4) mod 3!
// So on ALL 9 reps (0,j,k), t_4 contributes c4 = (a4_d * b4_d * c4_d) in {0, 1, 2}!

// List of all 33 rank-<=1 2x2 matrices over F_3: encoded as 4-tuple [q00, q01, q10, q11]
struct Mat2 { uint8_t m[4]; };
static vector<Mat2> R1_LIST;
static int R1_ID[81]; // maps 0..80 (base-3 of [m00,m01,m10,m11]) -> 0..32 or -1

// Precompute compatibility table: for every triple (qA, qB, qC) in [0..32]^3, store all (a,b,c) in (F_3^2)^3 s.t.
//   qA = b c^T, qB = c a^T, qC = a b^T!
struct V2 { uint8_t x, y; };
struct V2T { V2 a, b, c; };
static vector<V2T> COMPAT[33][33][33];

static inline int pack_m2(uint8_t m00, uint8_t m01, uint8_t m10, uint8_t m11) {
    return ((m00 * 3 + m01) * 3 + m10) * 3 + m11;
}

void init_tables() {
    fill(R1_ID, R1_ID + 81, -1);
    for (int id = 0; id < 81; ++id) {
        uint8_t m00 = id / 27, m01 = (id / 9) % 3, m10 = (id / 3) % 3, m11 = id % 3;
        uint8_t det = sub3(mul3(m00, m11), mul3(m01, m10));
        if (det == 0) {
            R1_ID[id] = (int)R1_LIST.size();
            R1_LIST.push_back({{m00, m01, m10, m11}});
        }
    }
    for (int a = 0; a < 9; ++a) {
        V2 va = {(uint8_t)(a/3), (uint8_t)(a%3)};
        for (int b = 0; b < 9; ++b) {
            V2 vb = {(uint8_t)(b/3), (uint8_t)(b%3)};
            for (int c = 0; c < 9; ++c) {
                V2 vc = {(uint8_t)(c/3), (uint8_t)(c%3)};
                int qA = R1_ID[pack_m2(mul3(vb.x,vc.x), mul3(vb.x,vc.y), mul3(vb.y,vc.x), mul3(vb.y,vc.y))];
                int qB = R1_ID[pack_m2(mul3(vc.x,va.x), mul3(vc.x,va.y), mul3(vc.y,va.x), mul3(vc.y,va.y))];
                int qC = R1_ID[pack_m2(mul3(va.x,vb.x), mul3(va.x,vb.y), mul3(va.y,vb.x), mul3(va.y,vb.y))];
                COMPAT[qA][qB][qC].push_back({va, vb, vc});
            }
        }
    }
}

// Solve sum_{j=0}^4 col_j * Q_j = RHS (3x4 system over F_3) where each Q_j in R1_LIST!
// RHS for D, G_0, G_0: d_0 x (e_0 f_0^T) + d_1 x (f_0 e_0^T)
// i.e. row 0 (d_0): [0, 1, 0, 0] (e_0 f_0^T), row 1 (d_1): [0, 0, 1, 0] (f_0 e_0^T), row 2 (d_2): [0, 0, 0, 0]!
// WAIT: Check M_cyc in (D, G_0, G_0), (G_0, D, G_0), (G_0, G_0, D):
//   M_cyc = sum E_{ij} x E_{jk} x E_{ki}.
//   (d_i, e_0=E_{01}, f_0=E_{10}): E_{00} x E_{01} x E_{10} -> d_0 x e_0 x f_0!
//   (d_i, f_0=E_{10}, e_0=E_{01}): E_{11} x E_{10} x E_{01} -> d_1 x f_0 x e_0!
//   Because M_cyc is invariant under cyclic shift (A,B,C)->(B,C,A):
//     In (B-diag, C-G0, A-G0): EXACT same RHS = d_0 x e_0 f_0^T + d_1 x f_0 e_0^T!
//     In (C-diag, A-G0, B-G0): EXACT same RHS = d_0 x e_0 f_0^T + d_1 x f_0 e_0^T!
// Returns all valid 5-tuples of R1_IDs (q_0..q_4)!
vector<array<uint8_t,5>> solve_placement(const uint8_t M_in[3][5]) {
    // RHS[3][4]
    uint8_t A[3][9] = {};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 5; ++c) A[r][c] = M_in[r][c];
    A[0][5+1] = 1; // row 0: [0,1,0,0]
    A[1][5+2] = 1; // row 1: [0,0,1,0]

    int piv_col[3] = {-1, -1, -1};
    int rank = 0;
    for (int col = 0; col < 5 && rank < 3; ++col) {
        int piv = -1;
        for (int r = rank; r < 3; ++r) if (A[r][col]) { piv = r; break; }
        if (piv == -1) continue;
        if (piv != rank) for (int j = 0; j < 9; ++j) swap(A[rank][j], A[piv][j]);
        if (A[rank][col] == 2) for (int j = 0; j < 9; ++j) A[rank][j] = mul3(A[rank][j], 2);
        for (int r = 0; r < 3; ++r) {
            if (r == rank || !A[r][col]) continue;
            uint8_t f = A[r][col];
            for (int j = 0; j < 9; ++j) A[r][j] = sub3(A[r][j], mul3(f, A[rank][j]));
        }
        piv_col[rank++] = col;
    }
    // Check consistency on rows >= rank
    for (int r = rank; r < 3; ++r)
        for (int k = 0; k < 4; ++k)
            if (A[r][5+k] != 0) return {};
    if (rank < 2) return {}; // impossible since RHS has 2 independent rows

    bool is_piv[5] = {};
    for (int r = 0; r < rank; ++r) is_piv[piv_col[r]] = true;
    vector<int> fcols;
    for (int c = 0; c < 5; ++c) if (!is_piv[c]) fcols.push_back(c);

    vector<array<uint8_t,5>> sols;
    if (rank == 3) {
        // 2 free cols -> 33*33 = 1089 combos!
        int f0 = fcols[0], f1 = fcols[1];
        for (int q0 = 0; q0 < 33; ++q0) {
            const auto& M0 = R1_LIST[q0].m;
            for (int q1 = 0; q1 < 33; ++q1) {
                const auto& M1 = R1_LIST[q1].m;
                array<uint8_t,5> res;
                res[f0] = q0; res[f1] = q1;
                bool ok = true;
                for (int r = 0; r < 3; ++r) {
                    uint8_t c0 = A[r][f0], c1 = A[r][f1];
                    int id = 0;
                    for (int k = 0; k < 4; ++k) {
                        uint8_t v = sub3(A[r][5+k], add3(mul3(c0, M0[k]), mul3(c1, M1[k])));
                        id = id * 3 + v;
                    }
                    int rid = R1_ID[id];
                    if (rid == -1) { ok = false; break; }
                    res[piv_col[r]] = rid;
                }
                if (ok) sols.push_back(res);
            }
        }
    } else if (rank == 2) {
        // 3 free cols -> 33^3 = 35937 combos (still fast if rare, let's check!)
        int f0 = fcols[0], f1 = fcols[1], f2 = fcols[2];
        for (int q0 = 0; q0 < 33; ++q0) {
            const auto& M0 = R1_LIST[q0].m;
            for (int q1 = 0; q1 < 33; ++q1) {
                const auto& M1 = R1_LIST[q1].m;
                for (int q2 = 0; q2 < 33; ++q2) {
                    const auto& M2 = R1_LIST[q2].m;
                    array<uint8_t,5> res;
                    res[f0] = q0; res[f1] = q1; res[f2] = q2;
                    bool ok = true;
                    for (int r = 0; r < 2; ++r) {
                        uint8_t c0 = A[r][f0], c1 = A[r][f1], c2 = A[r][f2];
                        int id = 0;
                        for (int k = 0; k < 4; ++k) {
                            uint8_t s = add3(add3(mul3(c0, M0[k]), mul3(c1, M1[k])), mul3(c2, M2[k]));
                            id = id * 3 + sub3(A[r][5+k], s);
                        }
                        int rid = R1_ID[id];
                        if (rid == -1) { ok = false; break; }
                        res[piv_col[r]] = rid;
                    }
                    if (ok) sols.push_back(res);
                }
            }
        }
    }
    return sols;
}

// Verify full 729 entries of A_4 4+6+12 decomposition mod 3!
struct Mat3 { uint8_t m[3][3]; };
Mat3 make_mat3(const array<uint8_t,3>& d, const V2& g0, const V2& g1, const V2& g2) {
    Mat3 M{};
    M.m[0][0] = d[0]; M.m[1][1] = d[1]; M.m[2][2] = d[2];
    // G_r = span{e_r=E_{r,r+1}, f_r=E_{r+1,r}}
    M.m[0][1] = g0.x; M.m[1][0] = g0.y;
    M.m[1][2] = g1.x; M.m[2][1] = g1.y;
    M.m[2][0] = g2.x; M.m[0][2] = g2.y;
    return M;
}
Mat3 act_K(const Mat3& M, int h) {
    // u_0=(1,0), u_1=(0,1), u_2=(0,0) -> h=(1,1) fixes G_0={(0,1),(1,0)}!
    int s[3] = {(h&1)?2:1, (h&2)?2:1, 1};
    Mat3 R{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R.m[i][j] = (M.m[i][j] * s[i] * s[j]) % 3;
    return R;
}
Mat3 act_eta(const Mat3& M, int r) {
    Mat3 R{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R.m[(i+r)%3][(j+r)%3] = M.m[i][j];
    return R;
}

bool verify_a4_22(const Mat3& A4, const Mat3& B4, const Mat3& C4,
                  const Mat3& A6, const Mat3& B6, const Mat3& C6,
                  const Mat3& A12, const Mat3& B12, const Mat3& C12) {
    uint8_t T[9][9][9] = {};
    auto add = [&](const Mat3& A, const Mat3& B, const Mat3& C) {
        for (int i = 0; i < 9; ++i) {
            uint8_t ai = A.m[i/3][i%3]; if (!ai) continue;
            for (int j = 0; j < 9; ++j) {
                uint8_t bj = B.m[j/3][j%3]; if (!bj) continue;
                uint8_t ab = (ai * bj) % 3;
                for (int k = 0; k < 9; ++k)
                    if (C.m[k/3][k%3]) T[i][j][k] = (T[i][j][k] + ab * C.m[k/3][k%3]) % 3;
            }
        }
    };
    for (int h = 0; h < 4; ++h) add(act_K(A4, h), act_K(B4, h), act_K(C4, h));
    for (int r = 0; r < 3; ++r)
        for (int h : {0, 1}) add(act_eta(act_K(A6, h), r), act_eta(act_K(B6, h), r), act_eta(act_K(C6, h), r));
    for (int r = 0; r < 3; ++r)
        for (int h = 0; h < 4; ++h) add(act_eta(act_K(A12, h), r), act_eta(act_K(B12, h), r), act_eta(act_K(C12, h), r));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                T[3*i+j][3*j+k][3*k+i] = sub3(T[3*i+j][3*j+k][3*k+i], 1);
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            for (int k = 0; k < 9; ++k)
                if (T[i][j][k] != 0) return false;
    return true;
}

// Fast check of the two all-distinct blocks (G_0, G_1, G_2) and (G_0, G_2, G_1) (16 entries total)!
// Wait: Contributors to (G_0, G_1, G_2) are:
//   4-seed: (g4A, g4B, g4C) with mult 1 (since circulant has same g in G_0, G_1, G_2!)
//   6-seed: ZERO! (6-seed only has G_0 in all 3 slots, so eta^r t_6 only hits (G_r, G_r, G_r)!)
//   12-seed: sum_{r=0}^2 eta^r t_12 projected to (G_0, G_1, G_2) ->
//     r=0: (g12A[0], g12B[1], g12C[2])
//     r=1: (g12A[2], g12B[0], g12C[1])  [since eta(G_2)=G_0, eta(G_0)=G_1, eta(G_1)=G_2]
//     r=2: (g12A[1], g12B[2], g12C[0])  [since eta^2(G_1)=G_0, eta^2(G_2)=G_1, eta^2(G_0)=G_2]
// Target in (G_0, G_1, G_2): e_0 x e_1 x e_2 (E_01 x E_12 x E_20 -> entry [0,0,0] = 1, rest 0)!
// Target in (G_0, G_2, G_1): f_0 x f_2 x f_1 (E_10 x E_02 x E_21 -> entry [1,1,1] = 1, rest 0)!
bool check_distinct_blocks(const V2& a4, const V2& b4, const V2& c4,
                           const V2 a12[3], const V2 b12[3], const V2 c12[3]) {
    auto getv = [](const V2& v, int idx) { return idx == 0 ? v.x : v.y; };
    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q)
            for (int s = 0; s < 2; ++s) {
                // (G_0, G_1, G_2)
                uint8_t v1 = (getv(a4,p)*getv(b4,q)*getv(c4,s)
                            + getv(a12[0],p)*getv(b12[1],q)*getv(c12[2],s)
                            + getv(a12[2],p)*getv(b12[0],q)*getv(c12[1],s)
                            + getv(a12[1],p)*getv(b12[2],q)*getv(c12[0],s)) % 3;
                uint8_t t1 = (p == 0 && q == 0 && s == 0) ? 1 : 0;
                if (v1 != t1) return false;
                // (G_0, G_2, G_1)
                uint8_t v2 = (getv(a4,p)*getv(b4,q)*getv(c4,s)
                            + getv(a12[0],p)*getv(b12[2],q)*getv(c12[1],s)
                            + getv(a12[2],p)*getv(b12[1],q)*getv(c12[0],s)
                            + getv(a12[1],p)*getv(b12[0],q)*getv(c12[2],s)) % 3;
                uint8_t t2 = (p == 1 && q == 1 && s == 1) ? 1 : 0;
                if (v2 != t2) return false;
            }
    return true;
}

int main() {
    auto t0 = chrono::steady_clock::now();
    init_tables();
    cout << "R1_LIST size = " << R1_LIST.size() << " (expect 33)" << endl;

    // Build all 27^3 = 19683 diagonal triples, group by DDD key
    vector<array<uint8_t,3>> all3(27);
    for (int x = 0; x < 27; ++x) all3[x] = {(uint8_t)(x/9), (uint8_t)((x/3)%3), (uint8_t)(x%3)};
    struct D3 { array<uint8_t,3> a, b, c; };

    auto first_nz = [](const array<uint8_t,3>& v) -> uint8_t {
        for (int i = 0; i < 3; ++i) if (v[i]) return v[i];
        return 0;
    };

    // Map for 6-seed DDD (mult=2); gauge-fix first_nz(A6_0) != 2 and first_nz(B6_0) != 2 (exact scaling on whole 6-seed!)
    unordered_map<uint32_t, vector<D3>> m6;
    for (int ia = 0; ia < 27; ++ia) {
        if (first_nz(all3[ia]) == 2) continue;
        for (int ib = 0; ib < 27; ++ib) {
            if (first_nz(all3[ib]) == 2) continue;
            for (int ic = 0; ic < 27; ++ic) {
                uint32_t k = pack_ddd(all3[ia], all3[ib], all3[ic], 2);
                m6[k].push_back({all3[ia], all3[ib], all3[ic]});
            }
        }
    }

    // List for 12-seed DDD (mult=1); gauge-fix first_nz(A12_0) != 2 and first_nz(B12_0) != 2,
    // AND by eta symmetry of 12-seed alone? Careful: eta rotates 12-seed's grades too, so fixing eta on 12-seed is 100% valid!
    // Wait: to keep it super simple & bug-free, just quotient 12-seed by eta (factor ~3) on all3[ia] being lexicographically <= its cyclic rotations!
    auto is_eta_min = [](const array<uint8_t,3>& v) {
        array<uint8_t,3> r1 = {v[2], v[0], v[1]};
        array<uint8_t,3> r2 = {v[1], v[2], v[0]};
        return v <= r1 && v <= r2;
    };
    vector<pair<uint32_t, D3>> list12;
    for (int ia = 0; ia < 27; ++ia) {
        if (first_nz(all3[ia]) == 2) continue;
        for (int ib = 0; ib < 27; ++ib) {
            if (first_nz(all3[ib]) == 2) continue;
            for (int ic = 0; ic < 27; ++ic) {
                uint32_t k = pack_ddd(all3[ia], all3[ib], all3[ic], 1);
                list12.push_back({k, {all3[ia], all3[ib], all3[ic]}});
            }
        }
    }

    // Target DDD for each of the 3 values of c4 = a4_d*b4_d*c4_d in {0, 1, 2}!
    // Actually we loop over (a4_d, b4_d, c4_d) in {0,1,2}^3 (quotienting by sign scaling: a4_d in {0,1}, b4_d in {0,1}, c4_d in {0,1,2} -> 12 combos!)
    uint32_t T_DDD = 6561; // (1,0,0,0,0,0,0,0,0) in base 3
    uint32_t ONES9 = (19683 - 1) / 2; // (1,1,1,1,1,1,1,1,1) in base 3

    cout << "list12=" << list12.size() << ", m6 keys=" << m6.size() << endl;

    uint64_t ddd_pairs = 0, placement_pass = 0, compat_pass = 0;
    for (uint8_t a4d : {0, 1})
    for (uint8_t b4d : {0, 1})
    for (uint8_t c4d : {0, 1, 2}) {
        uint8_t prod4 = mul3(mul3(a4d, b4d), c4d);
        uint32_t tgt = sub_k(T_DDD, prod4 * ONES9, 9);
        for (const auto& [k12, d12] : list12) {
            uint32_t need6 = sub_k(tgt, k12, 9);
            auto it6 = m6.find(need6);
            if (it6 == m6.end()) continue;
            for (const auto& d6 : it6->second) {
                ++ddd_pairs;
                // Build 3x5 matrices for A, B, C placements!
                // Contributors j=0..4 at base grade G_0:
                //   j=0: 4-seed (mu=1, diag = a4d*(1,1,1))
                //   j=1: 6-seed (mu=2, diag = d6)
                //   j=2: eta^0(12-seed) (mu=1, uses G_0 of 12-seed, diag = d12)
                //   j=3: eta^1(12-seed) (mu=1, uses G_2 of 12-seed, diag = eta^1(d12) = (d12[2], d12[0], d12[1]))
                //   j=4: eta^2(12-seed) (mu=1, uses G_1 of 12-seed, diag = eta^2(d12) = (d12[1], d12[2], d12[0]))
                auto build_M = [&](uint8_t s4, const array<uint8_t,3>& v6, const array<uint8_t,3>& v12, uint8_t M[3][5]) {
                    for (int i = 0; i < 3; ++i) {
                        M[i][0] = s4;
                        M[i][1] = mul3(2, v6[i]);
                        M[i][2] = v12[i];
                        M[i][3] = v12[(i + 2) % 3];
                        M[i][4] = v12[(i + 1) % 3];
                    }
                };
                uint8_t MA[3][5], MB[3][5], MC[3][5];
                build_M(a4d, d6.a, d12.a, MA);
                build_M(b4d, d6.b, d12.b, MB);
                build_M(c4d, d6.c, d12.c, MC);

                auto sA = solve_placement(MA);
                if (sA.empty()) continue;
                auto sB = solve_placement(MB);
                if (sB.empty()) continue;
                auto sC = solve_placement(MC);
                if (sC.empty()) continue;
                ++placement_pass;

                // Fast check if any triple (xA, xB, xC) is compatible on all 5 contributors j=0..4!
                // First filter sB against sA? Even simpler: precompute per j=0..4 which (qA,qB) have non-empty union over qC!
                // Actually let's check sizes — only join when compatible!
                // Index sC by (qC[0], qC[1])? Even faster: since COMPAT[qA][qB][qC] is sparse (only ~729/(33^3) = 2% nonempty!),
                // for each xA in sA and xB in sB, check if for ALL j=0..4 there exists at least one qC!
                // Wait: let's build a 64-bit mask mask_qC[qA][qB] of valid qC in 0..32!
                static uint64_t valid_C_mask[33][33];
                static bool mask_init = false;
                if (!mask_init) {
                    for (int a = 0; a < 33; ++a)
                        for (int b = 0; b < 33; ++b) {
                            uint64_t m = 0;
                            for (int c = 0; c < 33; ++c)
                                if (!COMPAT[a][b][c].empty()) m |= (1ULL << c);
                            valid_C_mask[a][b] = m;
                        }
                    mask_init = true;
                }
                // Precompute sC bitmask per j? No, store sC grouped or scan!
                // Check max(sA*sB) quickly:
                for (const auto& xA : sA) {
                    for (const auto& xB : sB) {
                        uint64_t m0 = valid_C_mask[xA[0]][xB[0]]; if (!m0) continue;
                        uint64_t m1 = valid_C_mask[xA[1]][xB[1]]; if (!m1) continue;
                        uint64_t m2 = valid_C_mask[xA[2]][xB[2]]; if (!m2) continue;
                        uint64_t m3 = valid_C_mask[xA[3]][xB[3]]; if (!m3) continue;
                        uint64_t m4 = valid_C_mask[xA[4]][xB[4]]; if (!m4) continue;
                        for (const auto& xC : sC) {
                            if (!((m0 >> xC[0]) & 1)) continue;
                            if (!((m1 >> xC[1]) & 1)) continue;
                            if (!((m2 >> xC[2]) & 1)) continue;
                            if (!((m3 >> xC[3]) & 1)) continue;
                            if (!((m4 >> xC[4]) & 1)) continue;
                            ++compat_pass;
                            // Test all witnesses for j=0, 2, 3, 4 (note j=1 is 6-seed, doesn't enter distinct blocks!)
                            const auto& w0 = COMPAT[xA[0]][xB[0]][xC[0]];
                            const auto& w1 = COMPAT[xA[1]][xB[1]][xC[1]];
                            const auto& w2 = COMPAT[xA[2]][xB[2]][xC[2]]; // G_0 of 12-seed
                            const auto& w3 = COMPAT[xA[3]][xB[3]][xC[3]]; // G_2 of 12-seed
                            const auto& w4 = COMPAT[xA[4]][xB[4]][xC[4]]; // G_1 of 12-seed
                            for (const auto& t0 : w0)
                            for (const auto& t2 : w2)
                            for (const auto& t3 : w3)
                            for (const auto& t4 : w4) {
                                V2 a12[3] = {t2.a, t4.a, t3.a};
                                V2 b12[3] = {t2.b, t4.b, t3.b};
                                V2 c12[3] = {t2.c, t4.c, t3.c};
                                if (check_distinct_blocks(t0.a, t0.b, t0.c, a12, b12, c12)) {
                                    // FULL HIT!! VERIFY ALL 729 ENTRIES!!
                                    const auto& t1 = w1[0];
                                    V2 z2 = {0, 0};
                                    Mat3 A4  = make_mat3({a4d,a4d,a4d}, t0.a, t0.a, t0.a);
                                    Mat3 B4  = make_mat3({b4d,b4d,b4d}, t0.b, t0.b, t0.b);
                                    Mat3 C4  = make_mat3({c4d,c4d,c4d}, t0.c, t0.c, t0.c);
                                    Mat3 A6  = make_mat3(d6.a, t1.a, z2, z2);
                                    Mat3 B6  = make_mat3(d6.b, t1.b, z2, z2);
                                    Mat3 C6  = make_mat3(d6.c, t1.c, z2, z2);
                                    Mat3 A12 = make_mat3(d12.a, a12[0], a12[1], a12[2]);
                                    Mat3 B12 = make_mat3(d12.b, b12[0], b12[1], b12[2]);
                                    Mat3 C12 = make_mat3(d12.c, c12[0], c12[1], c12[2]);
                                    if (verify_a4_22(A4,B4,C4, A6,B6,C6, A12,B12,C12)) {
                                        cout << "!!! VERIFIED RANK-22 A4 (4+6+12) HIT OVER F_3 !!!" << endl;
                                        return 0;
                                    } else {
                                        cout << "BUG: block match failed full 729 verify!" << endl;
                                        return 2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    auto dt = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
    cout << "A4 4+6+12 over F_3 EXHAUSTIVE DONE in " << dt << " ms: ddd_pairs=" << ddd_pairs
         << " placement_pass=" << placement_pass << " compat_pass=" << compat_pass << " hits=0" << endl;
    return 0;
}
