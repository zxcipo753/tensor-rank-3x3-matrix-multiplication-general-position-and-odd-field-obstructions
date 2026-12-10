#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

using namespace std;

// Exact exhaustive solver for the K x <tau> (1 + 3 + 6 + 12) rank-22 ansatz over F_3!
// Group K = F_2^2 acting by conjugation by diag((-1)^{h.u_i}) with u_0=(1,0), u_1=(0,1), u_2=(0,0).
// Grades:
//   g=0: V_0 = span{E_00, E_11, E_22} (dim 3)
//   g=1: V_1 = span{E_02, E_20}       (dim 2)
//   g=2: V_2 = span{E_12, E_21}       (dim 2)
//   g=3: V_3 = span{E_01, E_10}       (dim 2)
//
// Invariant tensor M_cyc = sum_{i,j,k} E_{ij} x E_{jk} x E_{ki} over F_3.
// Fixed cube over F_3 is FORCED to be I^{otimes 3} (unique, since N(t) vanishes on all (e,e,e) coords!).
// Seeds (A,B,C) with multiplicities n mod 3:
//   12-seed: n = 4 == 1 (mod 3), arbitrary A,B,C in M_3(F_3)
//    6-seed: n = 2 (mod 3), H = <h> WLOG h = 3 = (1,1) (+ eigenspace V_0+V_3, - eigenspace V_1+V_2).
//            Two sign triples up to tau: (+++) -> A,B,C in V_0+V_3; (+--) -> A in V_0+V_3, B,C in V_1+V_2.
//    3-seed: n = 1 (mod 3), homogeneous A in V_a, B in V_b, C in V_c with a^b^c = 0.
//            Grade triples (up to tau & 1<->2 swap when compatible):
//            (0,0,0), (0,3,3), (0,1,1), (1,2,3), (1,3,2).

static inline uint8_t add3(uint8_t a, uint8_t b) { uint8_t s = a + b; return s >= 3 ? s - 3 : s; }
static inline uint8_t sub3(uint8_t a, uint8_t b) { return a >= b ? a - b : a + 3 - b; }
static inline uint8_t mul3(uint8_t a, uint8_t b) { return (uint8_t)((a * b) % 3); }

// Represent a cyclic 3x3x3 tensor on D^3 (with zero diagonal (i,i,i)) as a 64-bit key:
// Actually 27 entries in {0,1,2} -> 27 * 2 = 54 bits! Wait: cyclic symmetry means only 11 orbits,
// but storing 11 orbits in 22 bits is super compact and exact!
// Orbit representatives for (i,j,k) in {0,1,2}^3 under cyclic shift (i,j,k)->(j,k,i):
// 3 fixed: (0,0,0),(1,1,1),(2,2,2) -> all 0 in M000 - I^3 and in N(t)!
// 8 size-3 orbits:
//   (0,0,1), (0,0,2), (1,1,0), (1,1,2), (2,2,0), (2,2,1), (0,1,2), (0,2,1)
static const int ORB000[8][3] = {
    {0,0,1}, {0,0,2}, {1,1,0}, {1,1,2}, {2,2,0}, {2,2,1}, {0,1,2}, {0,2,1}
};

static inline uint32_t pack_000(const array<uint8_t, 3>& a, const array<uint8_t, 3>& b, const array<uint8_t, 3>& c, uint8_t mult) {
    uint32_t key = 0;
    for (int t = 0; t < 8; ++t) {
        int i = ORB000[t][0], j = ORB000[t][1], k = ORB000[t][2];
        uint8_t v = (a[i]*b[j]*c[k] + b[i]*c[j]*a[k] + c[i]*a[j]*b[k]) % 3;
        v = mul3(v, mult);
        key = key * 3 + v;
    }
    return key;
}

static inline uint32_t add_key(uint32_t k1, uint32_t k2, int len) {
    uint32_t res = 0, p = 1;
    for (int t = 0; t < len; ++t) {
        uint8_t d1 = k1 % 3, d2 = k2 % 3;
        k1 /= 3; k2 /= 3;
        res += ((d1 + d2) % 3) * p;
        p *= 3;
    }
    return res;
}
static inline uint32_t sub_key(uint32_t k1, uint32_t k2, int len) {
    uint32_t res = 0, p = 1;
    for (int t = 0; t < len; ++t) {
        uint8_t d1 = k1 % 3, d2 = k2 % 3;
        k1 /= 3; k2 /= 3;
        res += ((d1 + 3 - d2) % 3) * p;
        p *= 3;
    }
    return res;
}

// Target for 000 block: M000 - I^3.
// On every off-diagonal orbit (i,j,k) != (i,i,i): M000=0, I^3=1 => target = 2 mod 3!
static uint32_t target_000() {
    uint32_t key = 0;
    for (int t = 0; t < 8; ++t) key = key * 3 + 2;
    return key;
}

// Grade block 0gg: entries indexed by (d in {0,1,2}, p in {0,1}, q in {0,1}) -> 12 entries in F_3 -> 3^12 = 531441!
// Let's compute exact target M_{0,g,g}[d, p, q]:
// Basis of V_0: d=0 -> E_00, d=1 -> E_11, d=2 -> E_22.
// Basis of V_g (g=1: (0,2),(2,0); g=2: (1,2),(2,1); g=3: (0,1),(1,0)):
static const int VG[4][2][2] = {
    {{-1,-1},{-1,-1}},
    {{0,2},{2,0}},
    {{1,2},{2,1}},
    {{0,1},{1,0}}
};

static uint32_t target_0gg(int g) {
    uint32_t key = 0;
    for (int d = 0; d < 3; ++d) {
        for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < 2; ++q) {
                // E_{d,d} x E_{r1,c1} x E_{r2,c2} appears in M_cyc iff d==r1 && c1==r2 && c2==d!
                int r1 = VG[g][p][0], c1 = VG[g][p][1];
                int r2 = VG[g][q][0], c2 = VG[g][q][1];
                uint8_t val = (d == r1 && c1 == r2 && c2 == d) ? 1 : 0;
                key = key * 3 + val;
            }
        }
    }
    return key;
}

// Contribution of a seed with diagonal parts (A0, B0, C0) and grade-g parts (Ag, Bg, Cg) with multiplicity mult:
// Block 0gg = mult * (A0 x Bg x Cg + B0 x Cg x Ag + C0 x Ag x Bg)
static inline uint32_t pack_0gg(
    const array<uint8_t,3>& A0, const array<uint8_t,3>& B0, const array<uint8_t,3>& C0,
    const array<uint8_t,2>& Ag, const array<uint8_t,2>& Bg, const array<uint8_t,2>& Cg,
    uint8_t mult)
{
    uint32_t key = 0;
    for (int d = 0; d < 3; ++d) {
        for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < 2; ++q) {
                uint8_t v = (A0[d]*Bg[p]*Cg[q] + B0[d]*Cg[p]*Ag[q] + C0[d]*Ag[p]*Bg[q]) % 3;
                v = mul3(v, mult);
                key = key * 3 + v;
            }
        }
    }
    return key;
}

// Target for abc block (a,b,c) distinct nonzero: (1,2,3) and (1,3,2), 2x2x2 = 8 entries -> 3^8 = 6561
static uint32_t target_abc(int ga, int gb, int gc) {
    uint32_t key = 0;
    for (int p = 0; p < 2; ++p) {
        int r1 = VG[ga][p][0], c1 = VG[ga][p][1];
        for (int q = 0; q < 2; ++q) {
            int r2 = VG[gb][q][0], c2 = VG[gb][q][1];
            for (int s = 0; s < 2; ++s) {
                int r3 = VG[gc][s][0], c3 = VG[gc][s][1];
                uint8_t val = (c1 == r2 && c2 == r3 && c3 == r1) ? 1 : 0;
                key = key * 3 + val;
            }
        }
    }
    return key;
}

static inline uint32_t pack_abc(
    const array<uint8_t,2>& Aa, const array<uint8_t,2>& Ba, const array<uint8_t,2>& Ca,
    const array<uint8_t,2>& Ab, const array<uint8_t,2>& Bb, const array<uint8_t,2>& Cb,
    const array<uint8_t,2>& Ac, const array<uint8_t,2>& Bc, const array<uint8_t,2>& Cc,
    uint8_t mult)
{
    uint32_t key = 0;
    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q)
            for (int s = 0; s < 2; ++s) {
                uint8_t v = (Aa[p]*Bb[q]*Cc[s] + Ba[p]*Cb[q]*Ac[s] + Ca[p]*Ab[q]*Bc[s]) % 3;
                v = mul3(v, mult);
                key = key * 3 + v;
            }
    return key;
}

struct Vec3Triple {
    array<uint8_t,3> a, b, c;
};
struct Vec2Triple {
    array<uint8_t,2> a, b, c;
};

// Gauge-canonicalize a seed's (A,B,C) on its diagonal part? Careful!
// A seed has 2 projective scalings (A -> s1 A, B -> s2 B, C -> (s1 s2)^{-1} C) and cyclic rotation tau.
// IMPORTANT: Scaling (A,B,C) affects ALL grades simultaneously!
// So we can gauge-fix on the FULL seed (or just gauge-fix when diagonal is nonzero; for 000 table,
// we only need to fix scaling/rotation ONCE per seed, so to be 100% safe and bug-free we only fix
// nothing or fix the global scaling on a nonzero diagonal vector, and keep all 0-diagonal variants!).
// Wait: 3^9 = 19683 is ALREADY tiny!! Let's check exact counts without risking ANY missed gauge case!
// Actually, for a seed with nonzero A0,B0,C0, scaling (A0, B0, C0) -> (-A0, -B0, C0) etc. is a factor of 4,
// and tau is a factor of 3 (only on 12-seed and +++ 6-seed and 000 3-seed).
// Even WITHOUT gauge fixing on 6-seed and 3-seed, let's check how many distinct 000 keys exist!

// Verify a complete solution by expanding all <=22 explicit terms in M_3^3 and checking all 729 entries!
struct Mat3 { uint8_t m[3][3]; };
Mat3 build_mat(const array<uint8_t,3>& v0, const array<uint8_t,2>& v1, const array<uint8_t,2>& v2, const array<uint8_t,2>& v3) {
    Mat3 M{};
    M.m[0][0] = v0[0]; M.m[1][1] = v0[1]; M.m[2][2] = v0[2];
    M.m[0][2] = v1[0]; M.m[2][0] = v1[1];
    M.m[1][2] = v2[0]; M.m[2][1] = v2[1];
    M.m[0][1] = v3[0]; M.m[1][0] = v3[1];
    return M;
}
Mat3 conj_mat(const Mat3& M, int h) {
    // u_0=(1,0), u_1=(0,1), u_2=(0,0)
    int s[3] = { (h & 1) ? 2 : 1, (h & 2) ? 2 : 1, 1 };
    Mat3 R{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R.m[i][j] = (M.m[i][j] * s[i] * s[j]) % 3;
    return R;
}

bool verify_full_22(
    const Mat3& A12, const Mat3& B12, const Mat3& C12,
    const Mat3& A6,  const Mat3& B6,  const Mat3& C6,
    const Mat3& A3,  const Mat3& B3,  const Mat3& C3)
{
    uint8_t T[9][9][9] = {};
    auto add_term = [&](const Mat3& A, const Mat3& B, const Mat3& C) {
        for (int i = 0; i < 9; ++i) {
            uint8_t ai = A.m[i/3][i%3]; if (!ai) continue;
            for (int j = 0; j < 9; ++j) {
                uint8_t bj = B.m[j/3][j%3]; if (!bj) continue;
                uint8_t ab = (ai * bj) % 3;
                for (int k = 0; k < 9; ++k) {
                    uint8_t ck = C.m[k/3][k%3];
                    if (ck) T[i][j][k] = (T[i][j][k] + ab * ck) % 3;
                }
            }
        }
    };
    auto add_cyc = [&](const Mat3& A, const Mat3& B, const Mat3& C) {
        add_term(A, B, C); add_term(B, C, A); add_term(C, A, B);
    };
    // 1 fixed cube: I x I x I
    Mat3 I{}; I.m[0][0] = I.m[1][1] = I.m[2][2] = 1;
    add_term(I, I, I);
    // 12-seed: sum over h in {0,1,2,3} of cyc(h.A12, h.B12, h.C12)
    for (int h = 0; h < 4; ++h) add_cyc(conj_mat(A12, h), conj_mat(B12, h), conj_mat(C12, h));
    // 6-seed: H = <3>, coset reps K/H = {0, 1}
    for (int h : {0, 1}) add_cyc(conj_mat(A6, h), conj_mat(B6, h), conj_mat(C6, h));
    // 3-seed: cyc(A3, B3, C3)
    add_cyc(A3, B3, C3);

    // Compare to M_cyc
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

int main() {
    auto t0 = chrono::steady_clock::now();
    // Build all 19683 triples in (F_3^3)^3, grouped by 000 key (mult=1 and mult=2).
    // Gauge-fix ONLY on 12-seed: fix scaling on A0, B0 if nonzero? Wait: if A0=0 we must NOT drop it!
    // Even better: to prevent missing any solution when A0=0, just quotient by scaling ONLY when checking,
    // OR let's first print how many distinct 000 keys exist!
    unordered_map<uint32_t, vector<Vec3Triple>> map000_m1, map000_m2;
    // Also a canonicalized map for 12-seed (quotienting by global scaling (-1,-1,1), (-1,1,-1), (1,-1,-1) -> factor 4, and cyclic tau -> factor 3!)
    // Wait: global scaling on a seed scales ALL grades of (A,B,C), so on 000 alone if A0,B0,C0 are all nonzero we can fix first nonzero entry of A0 and B0 to 1,
    // and we still keep A0=0 or B0=0 freely. Let's check sizes first!
    vector<array<uint8_t,3>> all3(27);
    for (int x = 0; x < 27; ++x) all3[x] = {(uint8_t)(x/9), (uint8_t)((x/3)%3), (uint8_t)(x%3)};
    vector<array<uint8_t,2>> all2(9);
    for (int x = 0; x < 9; ++x) all2[x] = {(uint8_t)(x/3), (uint8_t)(x%3)};

    // Precompute canonical representatives for 12-seed's diagonal (quotienting by 4 sign scalings of (A,B,C) and 3 cyclic rotations of (A,B,C))
    // Careful: if A0=0 then sign scaling on A doesn't change A0 (it changes A_g!), so ONLY canonicalize sign on a vector if that vector is nonzero!
    // Even simpler: just keep all 19683 for 6-seed and 3-seed, and on 12-seed fix first nonzero of A0=1 (if A0!=0) and first nonzero of B0=1 (if B0!=0) and A0 <= B0 <= C0?
    // Wait: tau permutes (A,B,C) -> (B,C,A), which is a symmetry of the WHOLE 12-seed! So WLOG we can require A0 <= B0 and A0 <= C0 lexicographically (strictly valid even if some are 0!).
    // And sign-scaling (A,B,C)->(s1 A, s2 B, s1*s2 C) is a symmetry of the WHOLE 12-seed! So if A0!=0 we can force first_nz(A0)==1, and if B0!=0 we can force first_nz(B0)==1!
    auto first_nz3 = [](const array<uint8_t,3>& v) -> uint8_t {
        for (int i = 0; i < 3; ++i) if (v[i]) return v[i];
        return 0;
    };

    vector<pair<uint32_t, Vec3Triple>> seed12_000;
    for (int ia = 0; ia < 27; ++ia) {
        if (first_nz3(all3[ia]) == 2) continue;
        for (int ib = 0; ib < 27; ++ib) {
            if (first_nz3(all3[ib]) == 2) continue;
            for (int ic = 0; ic < 27; ++ic) {
                // Canonical cyclic shift on (ia, ib, ic) ONLY after ignoring sign? Wait: fixing first_nz on A0, B0 breaks cyclic symmetry with C0!
                // So DO NOT mix cyclic symmetry with first_nz on B0 — just use first_nz(A0)!=2 and first_nz(B0)!=2 (exact factor 4 on nonzero, 0 missed cases!).
                uint32_t k = pack_000(all3[ia], all3[ib], all3[ic], 1);
                seed12_000.push_back({k, {all3[ia], all3[ib], all3[ic]}});
            }
        }
    }
    for (int ia = 0; ia < 27; ++ia)
        for (int ib = 0; ib < 27; ++ib)
            for (int ic = 0; ic < 27; ++ic) {
                uint32_t k1 = pack_000(all3[ia], all3[ib], all3[ic], 1);
                uint32_t k2 = pack_000(all3[ia], all3[ib], all3[ic], 2);
                map000_m1[k1].push_back({all3[ia], all3[ib], all3[ic]});
                map000_m2[k2].push_back({all3[ia], all3[ib], all3[ic]});
            }

    cout << "seed12_000 entries: " << seed12_000.size()
         << ", distinct 000 keys: " << map000_m1.size() << endl;

    uint32_t T000 = target_000();
    uint32_t T0g[4] = {0, target_0gg(1), target_0gg(2), target_0gg(3)};
    uint32_t T123 = target_abc(1, 2, 3);
    uint32_t T132 = target_abc(1, 3, 2);

    // Helper: solve a single grade g where ONLY 12-seed contributes (returns all valid (A12_g, B12_g, C12_g))
    auto solve_g_only12 = [&](const Vec3Triple& d12, int g, uint32_t tgt) {
        vector<Vec2Triple> sols;
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b)
                for (int c = 0; c < 9; ++c)
                    if (pack_0gg(d12.a, d12.b, d12.c, all2[a], all2[b], all2[c], 1) == tgt)
                        sols.push_back({all2[a], all2[b], all2[c]});
        return sols;
    };

    // Helper: solve a single grade g where 12-seed (mult 1) + 6-seed (mult 2, with diagonal d6) contribute
    // Wait: for 6-seed with signs (+--), A6 is in V_0+V_3 and B6,C6 are in V_1+V_2!
    // So for g=1 or g=2 under (+--), A6_g = 0 and B6_0 = C6_0 = 0!
    // Thus 6-seed contributes 2 * (A6_0 x B6_g x C6_g) to block 0gg! (Only 2 vectors B6_g, C6_g: 81 choices!)
    auto solve_g_12_and_6_pmm = [&](const Vec3Triple& d12, const array<uint8_t,3>& A6_0, int g, uint32_t tgt) {
        unordered_map<uint32_t, vector<pair<array<uint8_t,2>, array<uint8_t,2>>>> m6;
        array<uint8_t,3> z3 = {0,0,0};
        array<uint8_t,2> z2 = {0,0};
        for (int b = 0; b < 9; ++b)
            for (int c = 0; c < 9; ++c) {
                uint32_t k6 = pack_0gg(A6_0, z3, z3, z2, all2[b], all2[c], 2);
                m6[k6].push_back({all2[b], all2[c]});
            }
        vector<pair<Vec2Triple, pair<array<uint8_t,2>, array<uint8_t,2>>>> sols;
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b)
                for (int c = 0; c < 9; ++c) {
                    uint32_t k12 = pack_0gg(d12.a, d12.b, d12.c, all2[a], all2[b], all2[c], 1);
                    uint32_t need = sub_key(tgt, k12, 12);
                    auto it = m6.find(need);
                    if (it != m6.end()) {
                        for (const auto& bc6 : it->second)
                            sols.push_back({{all2[a], all2[b], all2[c]}, bc6});
                    }
                }
        return sols;
    };

    uint64_t total_hits = 0;

    // =========================================================================
    // FAMILY 1: 6-seed is (+--), 3-seed MUST be (0,0,0) (by pruning lemma)!
    // Here 6-seed has A6 in V_0+V_3, B6,C6 in V_1+V_2 -> ZERO contribution to 000!
    // So 12-seed + 3-seed must solve 000!
    // And on g=3: 6-seed has B6_3=C6_3=0 -> ZERO contribution to 033! 3-seed has ZERO in g=1,2,3!
    // So on g=3, ONLY 12-seed solves 033!!
    // WAIT A SECOND! CHECK THAT!
    // For (+--), B6, C6 in V_1+V_2 => B6_3=C6_3=0 => 6-seed has ZERO contribution to 033!
    // So 12-seed ALONE must solve 033! That filters 99.9% of 000 matches INSTANTLY!
    // =========================================================================
    cout << "\n--- Running Family 1: 6-seed=(+--), 3-seed=(0,0,0) ---" << endl;
    uint64_t f1_000_pairs = 0, f1_g3_surv = 0, f1_g12_surv = 0;
    // Notice we only need to know whether SOME 3-seed solves T000 - k12!
    // Group seed12_000 by (A12_0, B12_0, C12_0) whose T000 - k12 exists in map000_m1!
    for (const auto& [k12, d12] : seed12_000) {
        uint32_t need3 = sub_key(T000, k12, 8);
        auto it3 = map000_m1.find(need3);
        if (it3 == map000_m1.end()) continue;
        ++f1_000_pairs;
        auto g3_sols = solve_g_only12(d12, 3, T0g[3]);
        if (g3_sols.empty()) continue;
        ++f1_g3_surv;
        // Now loop over A6_0 in F_3^3 (only 14 projective choices: 0 + 13 nonzero with first_nz==1!)
        for (int ia6 = 0; ia6 < 27; ++ia6) {
            if (first_nz3(all3[ia6]) == 2) continue;
            auto g1_sols = solve_g_12_and_6_pmm(d12, all3[ia6], 1, T0g[1]);
            if (g1_sols.empty()) continue;
            auto g2_sols = solve_g_12_and_6_pmm(d12, all3[ia6], 2, T0g[2]);
            if (g2_sols.empty()) continue;
            ++f1_g12_surv;
            // Now check abc blocks (1,2,3) and (1,3,2)!
            // 6-seed has A6_3 in F_3^2 (9 choices), B6_1, C6_1 from g1_sols, B6_2, C6_2 from g2_sols!
            // 6-seed contributes 2 * (A6_3 x B6_1 x C6_2) to (3,1,2) == (1,2,3) (cyclic shift: C6_2 in 2, A6_3 in 3, B6_1 in 1 => (B6_1, C6_2, A6_3) in (1,2,3)!)
            // Wait: let's use exact pack_abc!
            // In pack_abc(Aa, Ba, Ca, Ab, Bb, Cb, Ac, Bc, Cc, mult), (a,b,c) = (1,2,3):
            // 6-seed has Aa=0, Ab=0, Ac=A6_3; Ba=B6_1, Bb=B6_2, Bc=0; Ca=C6_1, Cb=C6_2, Cc=0!
            array<uint8_t,2> z2 = {0,0};
            for (const auto& s3 : g3_sols) {
                for (const auto& s1 : g1_sols) {
                    for (const auto& s2 : g2_sols) {
                        uint32_t k12_123 = pack_abc(s1.first.a, s1.first.b, s1.first.c,
                                                    s2.first.a, s2.first.b, s2.first.c,
                                                    s3.a, s3.b, s3.c, 1);
                        uint32_t k12_132 = pack_abc(s1.first.a, s1.first.b, s1.first.c,
                                                    s3.a, s3.b, s3.c,
                                                    s2.first.a, s2.first.b, s2.first.c, 1);
                        uint32_t need_123 = sub_key(T123, k12_123, 8);
                        uint32_t need_132 = sub_key(T132, k12_132, 8);
                        for (int a63 = 0; a63 < 9; ++a63) {
                            uint32_t k6_123 = pack_abc(z2, s1.second.first, s1.second.second,
                                                       z2, s2.second.first, s2.second.second,
                                                       all2[a63], z2, z2, 2);
                            if (k6_123 != need_123) continue;
                            uint32_t k6_132 = pack_abc(z2, s1.second.first, s1.second.second,
                                                       all2[a63], z2, z2,
                                                       z2, s2.second.first, s2.second.second, 2);
                            if (k6_132 != need_132) continue;
                            // FULL HIT!! VERIFY ALL 729 COORDINATES!
                            const auto& d3 = it3->second[0];
                            Mat3 A12 = build_mat(d12.a, s1.first.a, s2.first.a, s3.a);
                            Mat3 B12 = build_mat(d12.b, s1.first.b, s2.first.b, s3.b);
                            Mat3 C12 = build_mat(d12.c, s1.first.c, s2.first.c, s3.c);
                            Mat3 A6  = build_mat(all3[ia6], z2, z2, all2[a63]);
                            Mat3 B6  = build_mat({0,0,0}, s1.second.first, s2.second.first, z2);
                            Mat3 C6  = build_mat({0,0,0}, s1.second.second, s2.second.second, z2);
                            Mat3 A3  = build_mat(d3.a, z2, z2, z2);
                            Mat3 B3  = build_mat(d3.b, z2, z2, z2);
                            Mat3 C3  = build_mat(d3.c, z2, z2, z2);
                            if (verify_full_22(A12,B12,C12, A6,B6,C6, A3,B3,C3)) {
                                ++total_hits;
                                cout << "!!! VERIFIED RANK-22 HIT IN FAMILY 1 !!!" << endl;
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
    cout << "Family 1 done: 000_d12=" << f1_000_pairs << " g3_surv=" << f1_g3_surv
         << " g12_surv=" << f1_g12_surv << " hits=" << total_hits << endl;

    // =========================================================================
    // FAMILY 2: 6-seed is (+++) -> A6, B6, C6 in V_0 + V_3 (ZERO in g=1 and g=2!!).
    // Subcases for 3-seed grade triple (a,b,c):
    //   2a: (0,0,0) -> ONLY 12-seed in g=1 AND g=2!!
    //   2b: (0,3,3) -> ONLY 12-seed in g=1 AND g=2!!
    //   2c: (0,1,1) -> ONLY 12-seed in g=2! (and 12-seed + 3-seed in g=1)
    //   2d: (1,2,3) or (1,3,2) -> ONLY 12-seed in g=1 AND g=2!!
    // WAIT A SECOND!! LOOK AT THAT MIRACLE:
    // In EVERY subcase of Family 2 (2a, 2b, 2c, 2d), AT LEAST ONE of g=1 or g=2 is solved by 12-seed ALONE!!
    // Let's precompute for EVERY d12 in seed12_000 whether solve_g_only12(d12, 2, T0g[2]) is NONEMPTY!!
    // =========================================================================
    cout << "\n--- Running Family 2: 6-seed=(+++), ALL 3-seed grade triples ---" << endl;
    vector<pair<uint32_t, Vec3Triple>> surv12_g2;
    for (const auto& item : seed12_000) {
        auto g2 = solve_g_only12(item.second, 2, T0g[2]);
        if (!g2.empty()) surv12_g2.push_back(item);
    }
    cout << "d12 surviving 12-seed-alone on g=2: " << surv12_g2.size() << " / " << seed12_000.size() << endl;

    // Also count how many survive BOTH g=1 and g=2!
    int surv_g12_cnt = 0;
    for (const auto& item : surv12_g2) {
        auto g1 = solve_g_only12(item.second, 1, T0g[1]);
        if (!g1.empty()) ++surv_g12_cnt;
    }
    cout << "d12 surviving 12-seed-alone on BOTH g=1 AND g=2: " << surv_g12_cnt << endl;

    // Now test ALL subcases of Family 2!
    // Subcase 2a/2b/2d: 12-seed solves BOTH g=1 and g=2 alone, AND 6-seed (+++) has ZERO in g=1 and g=2,
    // so in (1,2,3) and (1,3,2), 6-seed has ZERO contribution!!
    // WAIT A SECOND!! CHECK THAT!!
    // Under 6-seed = (+++), A6, B6, C6 are in V_0 + V_3, so A6_1=B6_1=C6_1=0 and A6_2=B6_2=C6_2=0!
    // Therefore in BOTH (1,2,3) and (1,3,2), 6-seed contributes ZERO!!
    // So in 2a ((0,0,0)) and 2b ((0,3,3)) and 2c ((0,1,1)), 3-seed ALSO contributes ZERO to (1,2,3) and (1,3,2)!
    // That means in 2a, 2b, 2c, 12-seed ALONE must solve BOTH (1,2,3) AND (1,3,2)!!
    // Let's check for EVERY d12 in surv12_g2 whether there even exist g1, g2, g3 for 12-seed solving BOTH (1,2,3) and (1,3,2) (or with a rank-1 3-seed in 2d)!
    uint64_t f2_abc_12alone = 0, f2_abc_with3 = 0;
    for (const auto& [k12, d12] : surv12_g2) {
        auto g2_sols = solve_g_only12(d12, 2, T0g[2]);
        auto g1_sols = solve_g_only12(d12, 1, T0g[1]);
        // First check subcases 2a, 2b, 2d (where g1_sols must be nonempty)
        if (!g1_sols.empty()) {
            // For any (s1, s2), can some s3 in F_3^6 make 12-seed match T123 and T132?
            // Notice: for fixed (s1, s2), 12-seed's contribution to (1,2,3) and (1,3,2) is LINEAR in (A12_3, B12_3, C12_3) (only 729 choices)!
            bool hit_12alone = false;
            bool hit_with3_123 = false;
            for (const auto& s1 : g1_sols) {
                for (const auto& s2 : g2_sols) {
                    for (int a3 = 0; a3 < 9; ++a3)
                    for (int b3 = 0; b3 < 9; ++b3)
                    for (int c3 = 0; c3 < 9; ++c3) {
                        uint32_t c123 = pack_abc(s1.a, s1.b, s1.c, s2.a, s2.b, s2.c, all2[a3], all2[b3], all2[c3], 1);
                        uint32_t c132 = pack_abc(s1.a, s1.b, s1.c, all2[a3], all2[b3], all2[c3], s2.a, s2.b, s2.c, 1);
                        if (c123 == T123 && c132 == T132) {
                            hit_12alone = true;
                            ++f2_abc_12alone;
                            // Verify if 000 + 033 can be completed by 6-seed + 3-seed (2a or 2b)!
                            // Check 2b (3-seed = (0,3,3)): 000 must be solved by 12-seed + 6-seed!
                            uint32_t need6_000 = sub_key(T000, k12, 8);
                            auto it6 = map000_m2.find(need6_000);
                            if (it6 != map000_m2.end()) {
                                // Check 033: 12-seed (fixed a3,b3,c3) + 6-seed (729 choices) + 3-seed (A3_0 in F_3^3, B3_3, C3_3 in F_3^2 -> 27*81=2187)
                                uint32_t k12_033 = pack_0gg(d12.a, d12.b, d12.c, all2[a3], all2[b3], all2[c3], 1);
                                uint32_t rem033 = sub_key(T0g[3], k12_033, 12);
                                // Hash all 3-seed (0,3,3) contributions: A3_0 x B3_3 x C3_3
                                unordered_map<uint32_t, tuple<int,int,int>> m3_033;
                                array<uint8_t,3> z3 = {0,0,0}; array<uint8_t,2> z2 = {0,0};
                                for (int x0 = 0; x0 < 27; ++x0)
                                    for (int xb = 0; xb < 9; ++xb)
                                        for (int xc = 0; xc < 9; ++xc)
                                            m3_033[pack_0gg(all3[x0], z3, z3, z2, all2[xb], all2[xc], 1)] = {x0, xb, xc};
                                for (const auto& d6 : it6->second) {
                                    for (int qa = 0; qa < 9; ++qa)
                                    for (int qb = 0; qb < 9; ++qb)
                                    for (int qc = 0; qc < 9; ++qc) {
                                        uint32_t k6_033 = pack_0gg(d6.a, d6.b, d6.c, all2[qa], all2[qb], all2[qc], 2);
                                        uint32_t need3_033 = sub_key(rem033, k6_033, 12);
                                        auto it33 = m3_033.find(need3_033);
                                        if (it33 != m3_033.end()) {
                                            auto [x0, xb, xc] = it33->second;
                                            Mat3 A12 = build_mat(d12.a, s1.a, s2.a, all2[a3]);
                                            Mat3 B12 = build_mat(d12.b, s1.b, s2.b, all2[b3]);
                                            Mat3 C12 = build_mat(d12.c, s1.c, s2.c, all2[c3]);
                                            Mat3 A6  = build_mat(d6.a, z2, z2, all2[qa]);
                                            Mat3 B6  = build_mat(d6.b, z2, z2, all2[qb]);
                                            Mat3 C6  = build_mat(d6.c, z2, z2, all2[qc]);
                                            Mat3 A3  = build_mat(all3[x0], z2, z2, z2);
                                            Mat3 B3  = build_mat(z3, z2, z2, all2[xb]);
                                            Mat3 C3  = build_mat(z3, z2, z2, all2[xc]);
                                            if (verify_full_22(A12,B12,C12, A6,B6,C6, A3,B3,C3)) {
                                                cout << "!!! VERIFIED RANK-22 HIT IN FAMILY 2b !!!" << endl;
                                                return 0;
                                            }
                                        }
                                    }
                                }
                            }
                            // Check 2a (3-seed = (0,0,0)): 033 solved by 12-seed + 6-seed!
                            uint32_t k12_033 = pack_0gg(d12.a, d12.b, d12.c, all2[a3], all2[b3], all2[c3], 1);
                            uint32_t need6_033 = sub_key(T0g[3], k12_033, 12);
                            for (const auto& [k6, d6vec] : map000_m2) {
                                uint32_t need3_000 = sub_key(sub_key(T000, k12, 8), k6, 8);
                                auto it30 = map000_m1.find(need3_000);
                                if (it30 == map000_m1.end()) continue;
                                for (const auto& d6 : d6vec) {
                                    for (int qa = 0; qa < 9; ++qa)
                                    for (int qb = 0; qb < 9; ++qb)
                                    for (int qc = 0; qc < 9; ++qc) {
                                        if (pack_0gg(d6.a, d6.b, d6.c, all2[qa], all2[qb], all2[qc], 2) == need6_033) {
                                            const auto& d3 = it30->second[0];
                                            array<uint8_t,2> z2 = {0,0};
                                            Mat3 A12 = build_mat(d12.a, s1.a, s2.a, all2[a3]);
                                            Mat3 B12 = build_mat(d12.b, s1.b, s2.b, all2[b3]);
                                            Mat3 C12 = build_mat(d12.c, s1.c, s2.c, all2[c3]);
                                            Mat3 A6  = build_mat(d6.a, z2, z2, all2[qa]);
                                            Mat3 B6  = build_mat(d6.b, z2, z2, all2[qb]);
                                            Mat3 C6  = build_mat(d6.c, z2, z2, all2[qc]);
                                            Mat3 A3  = build_mat(d3.a, z2, z2, z2);
                                            Mat3 B3  = build_mat(d3.b, z2, z2, z2);
                                            Mat3 C3  = build_mat(d3.c, z2, z2, z2);
                                            if (verify_full_22(A12,B12,C12, A6,B6,C6, A3,B3,C3)) {
                                                cout << "!!! VERIFIED RANK-22 HIT IN FAMILY 2a !!!" << endl;
                                                return 0;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Check 2d: 3-seed = (1,2,3) -> c132 == T132 AND T123 - c123 is rank <= 1 (a single 2x2x2 simple tensor!)
                        // (By 1<->2 swap, (1,3,2) is symmetric to (1,2,3)!)
                        if (c132 == T132) {
                            uint32_t diff123 = sub_key(T123, c123, 8);
                            // Test if diff123 is a rank <= 1 tensor of size 2x2x2!
                            uint8_t D[2][2][2];
                            uint32_t tmp = diff123;
                            for (int p = 1; p >= 0; --p)
                                for (int q = 1; q >= 0; --q)
                                    for (int s = 1; s >= 0; --s) { D[p][q][s] = tmp % 3; tmp /= 3; }
                            // Check if all 3 flattenings have rank <= 1 (i.e. all 2x2 minors vanish) -> brute check against 9^3? Even faster: check 2x2x2 directly!
                            for (int u1 = 0; u1 < 9; ++u1)
                            for (int u2 = 0; u2 < 9; ++u2)
                            for (int u3 = 0; u3 < 9; ++u3) {
                                uint32_t k3t = 0;
                                for (int p = 0; p < 2; ++p)
                                    for (int q = 0; q < 2; ++q)
                                        for (int s = 0; s < 2; ++s)
                                            k3t = k3t * 3 + (all2[u1][p]*all2[u2][q]*all2[u3][s]) % 3;
                                if (k3t == diff123) {
                                    ++f2_abc_with3;
                                    // Check 000 + 033 by 12-seed + 6-seed!
                                    uint32_t need6_000 = sub_key(T000, k12, 8);
                                    auto it6 = map000_m2.find(need6_000);
                                    if (it6 != map000_m2.end()) {
                                        uint32_t k12_033 = pack_0gg(d12.a, d12.b, d12.c, all2[a3], all2[b3], all2[c3], 1);
                                        uint32_t need6_033 = sub_key(T0g[3], k12_033, 12);
                                        for (const auto& d6 : it6->second)
                                            for (int qa = 0; qa < 9; ++qa)
                                            for (int qb = 0; qb < 9; ++qb)
                                            for (int qc = 0; qc < 9; ++qc)
                                                if (pack_0gg(d6.a, d6.b, d6.c, all2[qa], all2[qb], all2[qc], 2) == need6_033) {
                                                    array<uint8_t,3> z3={0,0,0}; array<uint8_t,2> z2={0,0};
                                                    Mat3 A12 = build_mat(d12.a, s1.a, s2.a, all2[a3]);
                                                    Mat3 B12 = build_mat(d12.b, s1.b, s2.b, all2[b3]);
                                                    Mat3 C12 = build_mat(d12.c, s1.c, s2.c, all2[c3]);
                                                    Mat3 A6  = build_mat(d6.a, z2, z2, all2[qa]);
                                                    Mat3 B6  = build_mat(d6.b, z2, z2, all2[qb]);
                                                    Mat3 C6  = build_mat(d6.c, z2, z2, all2[qc]);
                                                    Mat3 A3  = build_mat(z3, all2[u1], z2, z2);
                                                    Mat3 B3  = build_mat(z3, z2, all2[u2], z2);
                                                    Mat3 C3  = build_mat(z3, z2, z2, all2[u3]);
                                                    if (verify_full_22(A12,B12,C12, A6,B6,C6, A3,B3,C3)) {
                                                        cout << "!!! VERIFIED RANK-22 HIT IN FAMILY 2d !!!" << endl;
                                                        return 0;
                                                    }
                                                }
                                    }
                                    goto done_2d_inner;
                                }
                            }
                            done_2d_inner:;
                        }
                    }
                }
            }
        }
    }
    cout << "Family 2a/2b/2d done: f2_abc_12alone=" << f2_abc_12alone << " f2_abc_with3=" << f2_abc_with3 << endl;

    // Also check Subcase 2c: 6-seed=(+++), 3-seed=(0,1,1)!
    // Here 12-seed solves g=2 alone, AND 12-seed solves BOTH (1,2,3) and (1,3,2) alone, AND 12-seed+6-seed solves 000 and 033!
    // Wait: on g=1, 12-seed + 3-seed(0,1,1) solves 011!
    uint64_t f2c_checked = 0;
    for (const auto& [k12, d12] : surv12_g2) {
        uint32_t need6_000 = sub_key(T000, k12, 8);
        auto it6 = map000_m2.find(need6_000);
        if (it6 == map000_m2.end()) continue;
        auto g2_sols = solve_g_only12(d12, 2, T0g[2]);
        // Precompute hash of 3-seed (0,1,1) contributions to 011
        unordered_map<uint32_t, tuple<int,int,int>> m3_011;
        array<uint8_t,3> z3={0,0,0}; array<uint8_t,2> z2={0,0};
        for (int x0 = 0; x0 < 27; ++x0)
            for (int xb = 0; xb < 9; ++xb)
                for (int xc = 0; xc < 9; ++xc)
                    m3_011[pack_0gg(all3[x0], z3, z3, z2, all2[xb], all2[xc], 1)] = {x0, xb, xc};
        // Find all (s1) where T0g[1] - k12(s1) is in m3_011!
        vector<pair<Vec2Triple, tuple<int,int,int>>> g1_3_sols;
        for (int a = 0; a < 9; ++a)
        for (int b = 0; b < 9; ++b)
        for (int c = 0; c < 9; ++c) {
            uint32_t k12_011 = pack_0gg(d12.a, d12.b, d12.c, all2[a], all2[b], all2[c], 1);
            auto it = m3_011.find(sub_key(T0g[1], k12_011, 12));
            if (it != m3_011.end()) g1_3_sols.push_back({{all2[a], all2[b], all2[c]}, it->second});
        }
        if (g1_3_sols.empty()) continue;
        ++f2c_checked;
        for (const auto& [s1, t3] : g1_3_sols) {
            for (const auto& s2 : g2_sols) {
                for (int a3 = 0; a3 < 9; ++a3)
                for (int b3 = 0; b3 < 9; ++b3)
                for (int c3 = 0; c3 < 9; ++c3) {
                    if (pack_abc(s1.a, s1.b, s1.c, s2.a, s2.b, s2.c, all2[a3], all2[b3], all2[c3], 1) != T123) continue;
                    if (pack_abc(s1.a, s1.b, s1.c, all2[a3], all2[b3], all2[c3], s2.a, s2.b, s2.c, 1) != T132) continue;
                    uint32_t k12_033 = pack_0gg(d12.a, d12.b, d12.c, all2[a3], all2[b3], all2[c3], 1);
                    uint32_t need6_033 = sub_key(T0g[3], k12_033, 12);
                    for (const auto& d6 : it6->second)
                        for (int qa = 0; qa < 9; ++qa)
                        for (int qb = 0; qb < 9; ++qb)
                        for (int qc = 0; qc < 9; ++qc)
                            if (pack_0gg(d6.a, d6.b, d6.c, all2[qa], all2[qb], all2[qc], 2) == need6_033) {
                                auto [x0, xb, xc] = t3;
                                Mat3 A12 = build_mat(d12.a, s1.a, s2.a, all2[a3]);
                                Mat3 B12 = build_mat(d12.b, s1.b, s2.b, all2[b3]);
                                Mat3 C12 = build_mat(d12.c, s1.c, s2.c, all2[c3]);
                                Mat3 A6  = build_mat(d6.a, z2, z2, all2[qa]);
                                Mat3 B6  = build_mat(d6.b, z2, z2, all2[qb]);
                                Mat3 C6  = build_mat(d6.c, z2, z2, all2[qc]);
                                Mat3 A3  = build_mat(all3[x0], z2, z2, z2);
                                Mat3 B3  = build_mat(z3, all2[xb], z2, z2);
                                Mat3 C3  = build_mat(z3, all2[xc], z2, z2);
                                if (verify_full_22(A12,B12,C12, A6,B6,C6, A3,B3,C3)) {
                                    cout << "!!! VERIFIED RANK-22 HIT IN FAMILY 2c !!!" << endl;
                                    return 0;
                                }
                            }
                }
            }
        }
    }
    auto dt = chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - t0).count();
    cout << "Family 2c done (checked=" << f2c_checked << "). Total time: " << dt << " ms. Total hits: " << total_hits << endl;
    return 0;
}
