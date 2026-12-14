// Round 347 (research round 678, STAGE_B_SPEC sections 3 and 9): sub-step (iv), the finite-J bulk conditions.
//
// HORIZON ROWS, rebuilt on the current state (HZShared), outside the Jacobian:
//   * x_H(theta_m): the root of 1 - beta^A beta_A / alpha^2 = 1 - PS^4 e^{2q} (BR^2 + r^2 BT^2) / PH^2 in domain 1, by
//     Newton in r at each Gauss-Legendre node theta_m (NTH = 4 nt + 24, python_bulk's projection rule), on Kadath's state;
//   * A0, B0, C0 at the surface: the linearised radial operator A F'' + B F' + C F of each equation's test row (equation,
//     k) on each field-mode column (F, j), theta-projected as python_bulk.abc_at -- the partials of the equations in the
//     36 field jets come from the generated stageB_gen.hpp (sbg::eq_*), the jets from Kadath's own fields at the points;
//   * ROUND 348 (research round 679, STAGE_B_SPEC section 10): the CONORMAL construction.  The principal symbol degenerates
//     for xi along the conormal beta_A (beta^A lowered with gamma: psi^4 e^{2q} (BR, r^2 BT)); at each node
//     xi = (1, r^2 BT / BR) -- beta_A up to a per-node factor, which cannot move an exact kernel (its vectors annihilate
//     A_beta node by node) and makes A_beta = A0 exactly where BT = 0 -- and
//     A_beta = p_20 xi_r^2 + p_11 xi_r xi_th + p_02 xi_th^2 (the d_r^2, d_r d_th, d_th^2 jets), projected as A0 was;
//   * per sector (twist: EQTW rows; scalar: the rest), on the padded tests / columns (EQTW, QB by 2, the rest by 1:
//     round 341's --horizon-pad), rows normalised by max |A, B, C|: the left kernel l of A0 (singular values < 1e-9, as
//     python_bulk.horizon_rows mode 'all'), w = l / rs;
//   * row q = sc_q sum_k w_qk sum_m W_m T_k(theta_m) E_k(r_H(theta_m), theta_m): the equations THEMSELVES on the surface
//     (l . E = 0 is the condition the tau projection discards); its derivative at fixed (x_H, l): sum P . d(jets).  At
//     J = 0 its linearisation is python_bulk's literal row l . (B0 F'(r_H) + C0 F(r_H)) (l kills A0); its value at the
//     J = 0 seed is the seed's own defect, which the defect correction (--defect) subtracts.  sc_q: python_bulk's scale
//     1 / max |v| of the row's radial-Chebyshev column vector at the (mean) surface radius.
// KOMAR's beta^phi TERM (Ope_kbphi), appended as one part to the Komar row:
//   the row is integ(KMG) = 2 pi R2^2 int KMG sin th dth; the term -psi^6 e^{2q} K^r_phi beta^phi inside KMG, with
//   K^r_phi = r^2 sin^2 th d_r beta^phi / (2 alpha e^{2q}) and d_r beta^phi = alpha Ombar_th / (psi^6 r^4 sin^3 th),
//   Ombar_th = d_th Q + 6 J sin^3 th (Q = sin^4 QB), contributes  -pi int_0^pi Ombar_th(R2) beta^phi(R2) dth,
//   beta^phi(R2, th) = - int_0^{1/R2} (alpha / psi^6) (Ombar_th / sin^3 th) u^2 du  (u = 1/r, domain 2), by Gauss-Legendre
//   in u and theta on Kadath's fields; exactly 0 (value and derivative) at J = 0 with QB = 0.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <mpi.h>
#include <iostream>
#include <vector>
#if defined(TRUMPET_STAGEB_NG10)
#include "stageB_gen_c3_ng10.hpp" // round 425: the 10-grade module
#elif defined(TRUMPET_STAGEB_NG8)
#include "stageB_gen_c3_ng8.hpp" // round 417: the 8-grade module (its equations are the C3 module's)
#elif defined(TRUMPET_STAGEB_C3)
#include "stageB_gen_c3.hpp"     // round 410 (V2): the same generated module as stageB_eval.hpp
#else
#include "stageB_gen.hpp"
#endif

extern "C" void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a, const int* lda, double* s,
                        double* u, const int* ldu, double* vt, const int* ldvt, double* work, const int* lwork, int* info);

namespace sbh {

// Gauss-Legendre nodes / weights on [a, b]
inline void gauss(int n, double a, double b, std::vector<double>& x, std::vector<double>& w)
{
    x.resize(n);
    w.resize(n);
    for (int i = 0; i < n; i++) {
        double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), dp = 0;
        for (int it = 0; it < 100; it++) {
            double p0 = 1, p1 = z;
            for (int k = 2; k <= n; k++) { const double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
            dp = n * (z * p1 - p0) / (z * z - 1);
            const double dz = p1 / dp;
            z -= dz;
            if (std::fabs(dz) < 1e-16) break;
        }
        x[n - 1 - i] = 0.5 * (b - a) * z + 0.5 * (b + a);
        w[n - 1 - i] = (b - a) / ((1 - z * z) * dp * dp);
    }
}

// the generated equations, in python_bulk's EQN order (EQTW, ESHR, ESHT, EPHI, EQFN, ESIG)
typedef void (*EqFn)(const sbg::cplx*, sbg::cplx, double, double, sbg::cplx&, sbg::cplx*, sbg::cplx*);
static const char* EQNAME[6] = {"EQTW", "ESHR", "ESHT", "EPHI", "EQFN", "ESIG"};
inline EqFn eqfn(int e)
{
    static const EqFn t[6] = {sbg::eq_EQ, sbg::eq_Eshr, sbg::eq_Eshth, sbg::eq_EPhi, sbg::eq_Eq, sbg::eq_Esigma};
    return t[e];
}
// test functions per equation (python_bulk.tests with --eqfn-sin2)
inline int ntests(int e, int NT) { return e == 0 ? NT - 1 : (e == 2 ? NT - 2 : NT); }
inline double test(int e, int k, double th)
{
    switch (e) {
    case 0: return std::cos((2 * k + 1) * th);
    case 2: return std::sin(2 * (k + 1) * th);
    case 4: return std::sin(th) * std::sin(th) * std::cos(2 * k * th);
    default: return std::cos(2 * k * th);
    }
}
// fields in python_bulk's FIELDS order (PS, PH, QF, BR, BT, QB): the generated jet block (sorted names: Phb 0, Qb 6, br 12,
// bt 18, psi2 24, qf 30; within a block 00 01 02 10 11 20) and the angular basis of a column (value, d/dth, d2/dth2) of
// the SYMPY field (q = sin^2 th QF, Q = sin^4 th QB)
static const int JBLK[6] = {24, 0, 30, 12, 18, 6};
static const char* FNAME[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};   // round 357: set to the reconstructions by --pv2
inline int ncols(int F, int NT) { return F == 4 ? NT - 2 : (F == 5 ? NT - 1 : NT); }
inline void angular(int F, int j, double t, double* o)
{
    const double s = std::sin(t), c = std::cos(t);
    if (F == 4) {
        const double w = 2.0 * (j + 1);
        o[0] = std::sin(w * t); o[1] = w * std::cos(w * t); o[2] = -w * w * std::sin(w * t);
        return;
    }
    if (F == 5) {
        const double w = 2.0 * j + 1, a = std::cos(w * t), a1 = -w * std::sin(w * t), a2 = -w * w * a;
        const double p = s * s * s * s, p1 = 4 * s * s * s * c, p2 = 12 * s * s * c * c - 4 * s * s * s * s;
        o[0] = p * a; o[1] = p1 * a + p * a1; o[2] = p2 * a + 2 * p1 * a1 + p * a2;
        return;
    }
    const double w = 2.0 * j, a = std::cos(w * t), a1 = -w * std::sin(w * t), a2 = -w * w * a;
    if (F == 2) {
        const double p = s * s, p1 = 2 * s * c, p2 = 2 * (c * c - s * s);
        o[0] = p * a; o[1] = p1 * a + p * a1; o[2] = p2 * a + 2 * p1 * a1 + p * a2;
        return;
    }
    o[0] = a; o[1] = a1; o[2] = a2;
}

// the left kernel of an m x n matrix (row-major): columns of U with singular value < tol (python_bulk: the last nk
// columns of U, nk = #(sv < tol)); returns m x nk (column-major) and the singular values
inline std::vector<double> left_kernel(const std::vector<double>& A, int m, int n, double tol, int& nk, std::vector<double>& sv)
{
    std::vector<double> a(static_cast<size_t>(m) * n);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) a[static_cast<size_t>(j) * m + i] = A[static_cast<size_t>(i) * n + j];
    const int mn = std::min(m, n);
    sv.assign(mn, 0.0);
    std::vector<double> U(static_cast<size_t>(m) * m), VT(1);
    int lwork = -1, info = 0, one = 1;
    double wq = 0;
    dgesvd_("A", "N", &m, &n, a.data(), &m, sv.data(), U.data(), &m, VT.data(), &one, &wq, &lwork, &info);
    lwork = static_cast<int>(wq) + 1;
    std::vector<double> work(lwork);
    dgesvd_("A", "N", &m, &n, a.data(), &m, sv.data(), U.data(), &m, VT.data(), &one, work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("horizon: dgesvd failed");
    nk = 0;
    for (double v : sv) if (v < tol) nk++;
    return std::vector<double>(U.begin() + static_cast<size_t>(m) * (m - nk), U.end());
}

}  // namespace sbh

// ---------------------------------------------------------------------------------------------------------------------
// The Kadath side (included after Kadath's headers): the shared horizon state, the horizon-row and Komar beta^phi Opes.
namespace sbh {

inline const Kadath::Val_domain& vd(const Kadath::Tensor& T, int dom)
{
    const Kadath::Array<int> ind(T.indices(0));
    return T(ind)(dom);
}
inline double at(const Kadath::Val_domain& v, const Kadath::Point& num)
{
    if (v.check_if_zero()) return 0.0;
    return v.get_base().summation(num, v.get_coef_ref());
}
// a cheap fingerprint of a Val_domain (its coefficients, position-weighted)
inline double fp(const Kadath::Val_domain& v)
{
    if (v.check_if_zero()) return 0.0;
    const Kadath::Array<double>& c = v.get_coef_ref();
    double s = 0.0;
    const int n = c.get_nbr();
    const double* p = c.get_data();
    for (int i = 0; i < n; i++) s += p[i] * (1.0 + 1e-3 * i);
    return s;
}
// CODE ROUND 463 (research rounds 1357 / 1363, SOLVER_S2's cache risk; side build only, DEFAULT OFF): STAGEB_CACHE_AUDIT=1 -- at every cache
// HIT of the horizon (HZShared::sync) and axial (Ope_kbphi) caches, the cached quantities are recomputed FRESH from the current inputs
// (identical inputs, a snapshot of every member the rebuild touches, restored afterwards: the solver's path is unchanged) and the
// discrepancy is logged, value and lane by lane ("#  CACHEAUDIT ...").  Unset: nothing here runs.
inline bool cache_audit_on()
{
    static const int v = [] { const char* e = std::getenv("STAGEB_CACHE_AUDIT"); return (e && std::string(e) == "1") ? 1 : 0; }();
    return v == 1;
}

// round 1371 (research round 1371, cache-audit follow-up; side build, DEFAULT OFF): with STAGEB_CACHE_AUDIT=1 and STAGEB_CACHE_AUDIT_DUMP=FILE,
// rank 0 writes the raw horizon basis at every value rebuild (REB: the rows w, their sectors and row scales sc, r_H, the values), a count at
// every derivative-lane build (LB), and at sampled cache hits (AUD: the first 200 and every 1000th) the cached and the FRESH w / sc / values /
// lanes / r_H, so the span, the basis and the lanes can be aligned offline (principal angles, the mapping of the cached rows onto the fresh
// ones with the actual row scales, by sector; root drift).  Unset: nothing here runs.
inline std::ofstream* cache_audit_dump()
{
    static std::ofstream* f = [] {
        const char* e = std::getenv("STAGEB_CACHE_AUDIT_DUMP");
        int ini = 0, rk = 0;
        MPI_Initialized(&ini);
        if (ini) MPI_Comm_rank(MPI_COMM_WORLD, &rk);
        if (!e || !cache_audit_on() || rk != 0) return static_cast<std::ofstream*>(nullptr);
        auto* o = new std::ofstream(e);
        *o << std::setprecision(17);
        return o;
    }();
    return f;
}

struct HZShared {
    const Kadath::System_of_eqs* sys = nullptr;
    const Kadath::Space* space = nullptr;
    int NT = 0, NTH = 0, dom = 1;
    double Jv = 0.0, lo = 0.0, hi = 0.0, r0 = 0.7793271081;
    std::vector<std::unique_ptr<Kadath::Ope_eq>> base, jet;     // 6 Kadath variables; 36 generated-order jets
    std::vector<double> th, W, rH;
    std::vector<Kadath::Point> num;
    // the test rows (global, python_bulk order: equation-major) and the padded columns
    std::vector<int> re, rk, cF, cj;                             // row: equation, k; column: field, j
    std::vector<int> rowsec;                                     // per registered row: 0 twist, 1 scalar
    std::vector<std::vector<double>> w;                          // per registered row: weights over the global test rows
    std::vector<double> sc, val, G, A0, B0, C0, Ab, xith, rHprev;  // Ab: A_beta; xith: xi_theta per node
    double drH = 0;                                              // the last rebuild's max |x_H change|
    std::vector<double> nodesv;                                  // per node: the pointwise symbol's singular values (6, descending)
    std::vector<double> drHhist;
    std::vector<std::vector<double>> dval;                       // per registered row, per lane
    std::vector<std::array<double, 36>> Jt;                      // the jets at the nodes (this state)
    std::vector<int> nker;                                       // kernel dimension per sector at the last rebuild
    std::vector<double> svmin;                                   // per sector: the largest kept / smallest dropped sv
    double fval = std::nan(""), tbuild = 0, tder = 0, xHspread = 0, fres = 0;
    std::vector<double> fder;
    long nbuild = 0, nder = 0, ncall = 0;
    bool built = false;
    int nlanes = 0;

    void init(const Kadath::System_of_eqs* s, const Kadath::Space* sp, int nt, double J, double l, double h)
    {
        sys = s; space = sp; NT = nt; Jv = J; lo = l; hi = h;
        NTH = 4 * NT + 24;
        gauss(NTH, 0.0, M_PI, th, W);
        if (const char* r0e = std::getenv("HZ_R0")) r0 = std::atof(r0e);   // round 414: continuation from a supplied r_H
        rH.assign(NTH, r0);
        num.assign(NTH, Kadath::Point(2));
        auto ope = [&](const std::string& ex) {
            char nrm[Kadath::LMAX];
            Kadath::trim_spaces(nrm, ex.c_str());
            return std::unique_ptr<Kadath::Ope_eq>(sys->give_ope(dom, nrm));
        };
        for (const char* F : FNAME) base.push_back(ope(F));
        // round 357: the full fields by FNAME (the puncture formulation's reconstructions under --pv2; unchanged otherwise)
        const char* bx[6] = {FNAME[1], "HZT", FNAME[3], FNAME[4], FNAME[0], "HZQ"};          // Phb Qb br bt psi2 qf
        for (const char* X : bx) {
            const std::string x(X);
            for (const std::string& e : {x, "dt(" + x + ")", "dt(dt(" + x + "))", "dr(" + x + ")", "dr(dt(" + x + "))",
                                          "dr(dr(" + x + "))"})
                jet.push_back(ope(e));
        }
        for (int e = 0; e < 6; e++) {
            const int depth = e == 0 ? 2 : 1, nk = ntests(e, NT);
            for (int k = 0; k <= nk - 1 - depth; k++) { re.push_back(e); rk.push_back(k); }
        }
        for (int F = 0; F < 6; F++) {
            const int depth = F == 5 ? 2 : 1, nc = ncols(F, NT);
            for (int j = 0; j <= nc - 1 - depth; j++) { cF.push_back(F); cj.push_back(j); }
        }
    }
    Kadath::Point point(double r, double t) const
    {
        Kadath::Point M(2);
        M.set(1) = r * std::sin(t);
        M.set(2) = r * std::cos(t);
        return space->get_domain(dom)->absol_to_num(M);
    }
    // the degenerate surface at node m on the jets' Terms (Newton in r)
    // ⚠ ROUND 414 (research round 871, stage D): Newton from the guess is kept EXACTLY as before and accepted when it converges inside
    // domain 1 [lo, hi] (production bitwise when the root is near the guess); otherwise a BRACKETED search: f on a log-spaced scan of
    // domain 1 (NSCAN points), the sign change nearest the guess, bisection to 1e-15 r.  HZ_R0=r (env): continuation -- the initial
    // guess r0 replaced by a supplied previous r_H.  nfallback counts the nodes that needed the bracket.
    mutable long nfallback = 0;
    double fval_at(const std::vector<Kadath::Term_eq>& T, int m, double r, double* dfo) const
    {
        const Kadath::Val_domain &ps = vd(T[24].get_val_t(), dom), &psr = vd(T[27].get_val_t(), dom),
                                 &ph = vd(T[0].get_val_t(), dom), &phr = vd(T[3].get_val_t(), dom),
                                 &br = vd(T[12].get_val_t(), dom), &brr = vd(T[15].get_val_t(), dom),
                                 &bt = vd(T[18].get_val_t(), dom), &btr = vd(T[21].get_val_t(), dom),
                                 &q = vd(T[30].get_val_t(), dom), &qr = vd(T[33].get_val_t(), dom);
        const Kadath::Point p = point(r, th[m]);
        const double PS = at(ps, p), PH = at(ph, p), BR = at(br, p), BT = at(bt, p), Q = at(q, p);
        const double dPS = at(psr, p), dPH = at(phr, p), dBR = at(brr, p), dBT = at(btr, p), dQ = at(qr, p);
        const double b2 = BR * BR + r * r * BT * BT, db2 = 2 * BR * dBR + 2 * r * BT * BT + 2 * r * r * BT * dBT;
        const double g = std::pow(PS, 4) * std::exp(2 * Q) / (PH * PH);
        const double dg = g * (4 * dPS / PS + 2 * dQ - 2 * dPH / PH);
        if (dfo) *dfo = -(dg * b2 + g * db2);
        return 1 - g * b2;
    }
    double locate(const std::vector<Kadath::Term_eq>& T, int m, double rg, double& res) const
    {
        double r = rg;
        bool conv = false;
        for (int it = 0; it < 60; it++) {
            if (!(r > lo && r < hi)) break;                     // left domain 1: Newton is not valid there (round 410's a = 0.9 failure)
            double df;
            const double f = fval_at(T, m, r, &df);
            const double dr = f / df;
            r -= dr;
            res = f;
            if (std::fabs(dr) < 1e-15 * r) { conv = true; break; }
        }
        if (conv && r > lo && r < hi && std::isfinite(r)) return r;
        // the bracket
        nfallback++;
        const int NSCAN = 400;
        double rp = 0, fp = 0, best = -1, bl = 0, bh = 0;
        for (int i = 0; i <= NSCAN; i++) {
            const double rr = lo * std::pow(hi / lo, (i + 0.5) / (NSCAN + 1.0));
            const double f = fval_at(T, m, rr, nullptr);
            if (i > 0 && std::isfinite(f) && std::isfinite(fp) && (f > 0) != (fp > 0)) {
                const double d = std::fabs(std::log(0.5 * (rr + rp) / rg));
                if (best < 0 || d < best) { best = d; bl = rp; bh = rr; }
            }
            rp = rr; fp = f;
        }
        if (best < 0) throw std::runtime_error("horizon: no sign change of f in domain 1 (node " + std::to_string(m) + ")");
        double fl = fval_at(T, m, bl, nullptr);
        for (int it = 0; it < 200 && bh - bl > 1e-15 * bh; it++) {
            const double mid = 0.5 * (bl + bh), fm = fval_at(T, m, mid, nullptr);
            if ((fm > 0) == (fl > 0)) { bl = mid; fl = fm; } else bh = mid;
        }
        r = 0.5 * (bl + bh);
        res = fval_at(T, m, r, nullptr);
        return r;
    }
    void rebuild(const std::vector<Kadath::Term_eq>& T)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const char* fix = std::getenv("HZ_RH_FIX");                 // diagnostic only: the surface pinned to a given sphere
        // round 350, diagnostic only: HZ_FREEZE_AFTER=N -- after N rebuilds x_H, the kernel weights l and the row scales are
        // held (the values and their jet derivatives are still evaluated on the current state: Newton exact for fixed rows)
        const char* frz = std::getenv("HZ_FREEZE_AFTER");
        const bool frozen = frz && built && nbuild >= std::atoi(frz);
        rHprev = rH;
        if (!frozen)
            for (int m = 0; m < NTH; m++) rH[m] = fix ? std::atof(fix) : locate(T, m, built ? rH[m] : r0, fres);
        if (const char* dmp = std::getenv("HZ_RH_DUMP")) {          // round 414: the located surface per node (diagnostic; first rebuild only)
            if (!built) { std::ofstream o(dmp); o << std::setprecision(17); for (int m = 0; m < NTH; m++) o << th[m] << " " << rH[m] << " " << fval_at(T, m, rH[m], nullptr) << "\n"; }
        }
        drH = 0;
        if (built) for (int m = 0; m < NTH; m++) drH = std::max(drH, std::fabs(rH[m] - rHprev[m]));
        drHhist.push_back(built ? drH : -1.0);
        double rmin = 1e300, rmax = -1e300, rbar = 0;
        for (int m = 0; m < NTH; m++) { rmin = std::min(rmin, rH[m]); rmax = std::max(rmax, rH[m]); rbar += rH[m] / NTH; }
        xHspread = rmax - rmin;
        Jt.assign(NTH, {});
        const int NR = static_cast<int>(re.size()), NC = static_cast<int>(cF.size());
        A0.assign(static_cast<size_t>(NR) * NC, 0.0); B0 = A0; C0 = A0; Ab = A0;
        xith.assign(NTH, 0.0);
        std::vector<double> E(static_cast<size_t>(NTH) * 6), P(static_cast<size_t>(NTH) * 6 * 36);
        std::vector<sbg::cplx> Hbuf(4096);
        for (int m = 0; m < NTH; m++) {
            num[m] = point(rH[m], th[m]);
            sbg::cplx jc[36];
            for (int a = 0; a < 36; a++) { Jt[m][a] = at(vd(T[a].get_val_t(), dom), num[m]); jc[a] = Jt[m][a]; }
            xith[m] = rH[m] * rH[m] * Jt[m][18] / Jt[m][12];          // r^2 BT / BR (bt_00, br_00)
            for (int e = 0; e < 6; e++) {
                sbg::cplx Ev, Pv[36];
                for (auto& x : Pv) x = 0.0;
                eqfn(e)(jc, sbg::cplx(rH[m]), th[m], Jv, Ev, Pv, Hbuf.data());
                E[m * 6 + e] = Ev.real();
                for (int a = 0; a < 36; a++) P[(static_cast<size_t>(m) * 6 + e) * 36 + a] = Pv[a].real();
            }
        }
        // the POINTWISE principal symbol at the conormal, per node: S[e][F] = p20 + p11 xi + p02 xi^2 (6 x 6), its singular values
        nodesv.assign(static_cast<size_t>(NTH) * 6, 0.0);
        for (int m = 0; m < NTH; m++) {
            std::vector<double> Sm(36);
            for (int e = 0; e < 6; e++)
                for (int F = 0; F < 6; F++) {
                    const double* p = &P[(static_cast<size_t>(m) * 6 + e) * 36 + JBLK[F]];
                    Sm[e * 6 + F] = p[5] + p[4] * xith[m] + p[2] * xith[m] * xith[m];
                }
            int nk = 0;
            std::vector<double> sv;
            (void)left_kernel(Sm, 6, 6, 0.0, nk, sv);
            for (int a = 0; a < 6; a++) nodesv[static_cast<size_t>(m) * 6 + a] = sv[a];
        }
        // A0, B0, C0 (python_bulk.abc_at at the surface): jets within a block 00 01 02 10 11 20
        for (int i = 0; i < NR; i++)
            for (int c = 0; c < NC; c++) {
                double a = 0, b = 0, cc = 0, ab = 0, ang[3];
                const int bk = JBLK[cF[c]];
                for (int m = 0; m < NTH; m++) {
                    angular(cF[c], cj[c], th[m], ang);
                    const double tw = W[m] * test(re[i], rk[i], th[m]);
                    const double* p = &P[(static_cast<size_t>(m) * 6 + re[i]) * 36 + bk];
                    a += tw * p[5] * ang[0];
                    ab += tw * (p[5] + p[4] * xith[m] + p[2] * xith[m] * xith[m]) * ang[0];
                    b += tw * (p[3] * ang[0] + p[4] * ang[1]);
                    cc += tw * (p[0] * ang[0] + p[1] * ang[1] + p[2] * ang[2]);
                }
                Ab[static_cast<size_t>(i) * NC + c] = ab;
                A0[static_cast<size_t>(i) * NC + c] = a; B0[static_cast<size_t>(i) * NC + c] = b; C0[static_cast<size_t>(i) * NC + c] = cc;
            }
        // per sector: the left kernel of A0 (sector rows x every padded column), rows normalised by max |A, B, C|
        std::vector<std::vector<double>> wn;
        std::vector<int> secn;
        nker.assign(2, 0); svmin.assign(4, 0.0);
        for (int s = 0; s < 2; s++) {
            std::vector<int> ri;
            for (int i = 0; i < NR; i++) if ((re[i] == 0) == (s == 0)) ri.push_back(i);
            const int m = static_cast<int>(ri.size());
            std::vector<double> A(static_cast<size_t>(m) * NC), rs(m, 0.0);
            for (int a = 0; a < m; a++) {
                for (int c = 0; c < NC; c++) {
                    const size_t ix = static_cast<size_t>(ri[a]) * NC + c;
                    rs[a] = std::max({rs[a], std::fabs(Ab[ix]), std::fabs(B0[ix]), std::fabs(C0[ix])});
                }
                for (int c = 0; c < NC; c++) A[static_cast<size_t>(a) * NC + c] = Ab[static_cast<size_t>(ri[a]) * NC + c] / rs[a];
            }
            int nk = 0;
            std::vector<double> sv;
            const std::vector<double> L = left_kernel(A, m, NC, 1e-9, nk, sv);
            nker[s] = nk;
            const int mn = static_cast<int>(sv.size());
            svmin[2 * s] = mn - nk - 1 >= 0 ? sv[mn - nk - 1] : 0.0;
            svmin[2 * s + 1] = nk > 0 ? sv[mn - nk] : 0.0;
            for (int q = 0; q < nk; q++) {
                std::vector<double> wq(NR, 0.0);
                for (int a = 0; a < m; a++) wq[ri[a]] = L[static_cast<size_t>(q) * m + a] / rs[a];
                wn.push_back(wq);
                secn.push_back(s);
            }
        }
        if (!built) { w = wn; rowsec = secn; }
        else if (frozen) {}                                           // round 350 diagnostic: l held
        else if (wn.size() != w.size())
            throw std::runtime_error("horizon: the left kernel changed dimension (" + std::to_string(w.size()) + " -> " +
                                     std::to_string(wn.size()) + ")");
        else { w = wn; rowsec = secn; }
        const int nrow = static_cast<int>(w.size());
        // scale (python_bulk: 1 / max |v|, v the row's domain-1 Chebyshev column vector at the surface radius)
        const double L = std::log(hi / lo), x0 = 2 * std::log(rbar / lo) / L - 1, xr = 2 / (rbar * L);
        const int NR1 = 33;
        std::vector<double> T0(NR1), T1(NR1);
        for (int i = 0; i < NR1; i++) {
            T0[i] = std::cos(i * std::acos(std::max(-1.0, std::min(1.0, x0))));
            const double s0 = std::sqrt(std::max(1e-300, 1 - x0 * x0));
            T1[i] = (i == 0 ? 0.0 : i * std::sin(i * std::acos(x0)) / s0) * xr;
        }
        if (!frozen) sc.assign(nrow, 0.0);
        val.assign(nrow, 0.0);
        G.assign(static_cast<size_t>(nrow) * NTH * 36, 0.0);
        for (int q = 0; q < nrow; q++) {
            double vmax = 0;
            for (int c = 0; c < NC; c++) {
                double b = 0, cc = 0;
                for (int i = 0; i < NR; i++) { b += w[q][i] * B0[static_cast<size_t>(i) * NC + c]; cc += w[q][i] * C0[static_cast<size_t>(i) * NC + c]; }
                for (int i = 0; i < NR1; i++) vmax = std::max(vmax, std::fabs(b * T1[i] + cc * T0[i]));
            }
            if (!frozen) sc[q] = 1.0 / vmax;
            for (int i = 0; i < NR; i++) {
                if (w[q][i] == 0.0) continue;
                for (int m = 0; m < NTH; m++) {
                    const double f = sc[q] * w[q][i] * W[m] * test(re[i], rk[i], th[m]);
                    val[q] += f * E[m * 6 + re[i]];
                    const double* p = &P[(static_cast<size_t>(m) * 6 + re[i]) * 36];
                    double* g = &G[(static_cast<size_t>(q) * NTH + m) * 36];
                    for (int a = 0; a < 36; a++) g[a] += f * p[a];
                }
            }
        }
        built = true;
        nbuild++;
        tbuild += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // round 1363 (STAGEB_CACHE_AUDIT=1): a value-cache hit -- the cached val (and the lanes the solver will use: the cached dval when the lane
    // fingerprints also hit, else lanes built from the cached G) against a FRESH rebuild from the current inputs; every member the rebuild
    // touches is snapshot and restored, so the solver's path is unchanged
    long naudit = 0;
    std::vector<std::vector<double>> lanes_from(const std::vector<Kadath::Term_eq>& T, int nl, const std::vector<double>& Gm) const
    {
        const int nrow = static_cast<int>(w.size());
        std::vector<std::vector<double>> out(nrow, std::vector<double>(nl, 0.0));
        for (int l = 0; l < nl; l++)
            for (int a = 0; a < 36; a++) {
                if (!T[a].has_der_t(l)) continue;
                const Kadath::Val_domain& d = vd(T[a].get_der_t(l), dom);
                if (d.check_if_zero()) continue;
                for (int m = 0; m < NTH; m++) {
                    const double dj = at(d, num[m]);
                    if (dj == 0.0) continue;
                    for (int q = 0; q < nrow; q++) out[q][l] += Gm[(static_cast<size_t>(q) * NTH + m) * 36 + a] * dj;
                }
            }
        return out;
    }
    void dump_basis(std::ofstream& o, const char* tg, const std::vector<std::vector<double>>& w_, const std::vector<int>& sec_,
                    const std::vector<double>& sc_, const std::vector<double>& v_, const std::vector<double>& rh_) const
    {
        for (size_t q = 0; q < w_.size(); q++) {
            o << tg << "W " << q << " " << (q < sec_.size() ? sec_[q] : -1) << " " << (q < sc_.size() ? sc_[q] : 0.0);
            for (double x : w_[q]) o << " " << x;
            o << "\n";
        }
        o << tg << "V";
        for (double x : v_) o << " " << x;
        o << "\n" << tg << "R";
        for (double x : rh_) o << " " << x;
        o << "\n";
    }
    void dump_lanes(std::ofstream& o, const char* tg, const std::vector<std::vector<double>>& L) const
    {
        for (size_t q = 0; q < L.size(); q++) {
            o << tg << "L " << q;
            for (double x : L[q]) o << " " << x;
            o << "\n";
        }
    }
    void audit_hit(int nl, bool newder)
    {
        naudit++;
        std::vector<Kadath::Term_eq> T;
        T.reserve(36);
        for (auto& o : jet) T.push_back(o->action());
        const auto rH_s = rH, val_s = val, G_s = G, A0_s = A0, B0_s = B0, C0_s = C0, Ab_s = Ab, xith_s = xith, rHprev_s = rHprev;
        const auto nodesv_s = nodesv, drHhist_s = drHhist, svmin_s = svmin;
        const auto Jt_s = Jt;
        const auto nker_s = nker;
        const double drH_s = drH, tbuild_s = tbuild, xHspread_s = xHspread, fres_s = fres;
        const long nbuild_s = nbuild;
        const auto w_s = w;                                       // round 1371: the snapshot completed (w, rowsec, sc, built, nfallback)
        const auto rowsec_s = rowsec;
        const auto sc_s = sc;
        const bool built_s = built;
        const long nfallback_s = nfallback;
        const std::vector<std::vector<double>> used = (nl > 0) ? (newder ? lanes_from(T, nl, G_s) : dval) : std::vector<std::vector<double>>();
        rebuild(T);
        if (std::ofstream* od = cache_audit_dump()) {             // round 1371: sampled raw dump (cached vs fresh)
            if (naudit <= 200 || naudit % 1000 == 0) {
                *od << "AUD " << naudit << " " << ncall << " " << nbuild_s << " " << nl << " " << (newder ? 1 : 0) << "\n";
                dump_basis(*od, "C", w_s, rowsec_s, sc_s, val_s, rH_s);
                dump_basis(*od, "F", w, rowsec, sc, val, rH);
                if (nl > 0) { dump_lanes(*od, "C", used); dump_lanes(*od, "F", lanes_from(T, nl, G)); }
            }
        }
        double dv = 0, vm = 0;
        for (size_t q = 0; q < val.size(); q++) { dv = std::max(dv, std::fabs(val[q] - val_s[q])); vm = std::max(vm, std::fabs(val[q])); }
        std::ostringstream ls;
        if (nl > 0) {
            const auto fresh = lanes_from(T, nl, G);
            for (int l = 0; l < nl; l++) {
                double dl = 0, lm = 0;
                for (size_t q = 0; q < fresh.size(); q++) {
                    const double u = (q < used.size() && l < static_cast<int>(used[q].size())) ? used[q][l] : 0.0;
                    dl = std::max(dl, std::fabs(fresh[q][l] - u)); lm = std::max(lm, std::fabs(fresh[q][l]));
                }
                ls << " L" << l << " " << dl << "/" << lm;
            }
        }
        std::cout << "#  CACHEAUDIT HZ dom " << dom << " call " << ncall << " hit " << naudit << ": value max|cached - fresh| " << std::setprecision(6)
                  << dv << " (max|fresh| " << vm << "); lanes " << nl << (nl > 0 ? (newder ? " (rebuilt from cached G)" : " (cached)") : "")
                  << " max|used - fresh| / max|fresh|:" << ls.str() << "\n";
        rH = rH_s; val = val_s; G = G_s; A0 = A0_s; B0 = B0_s; C0 = C0_s; Ab = Ab_s; xith = xith_s; rHprev = rHprev_s;
        nodesv = nodesv_s; drHhist = drHhist_s; svmin = svmin_s; Jt = Jt_s; nker = nker_s;
        drH = drH_s; tbuild = tbuild_s; xHspread = xHspread_s; fres = fres_s; nbuild = nbuild_s;
        w = w_s; rowsec = rowsec_s; sc = sc_s; built = built_s; nfallback = nfallback_s;
    }
    // called by every horizon-row Ope: rebuild on a new state, derivative lanes on new lanes
    void sync()
    {
        ncall++;
        std::vector<Kadath::Term_eq> B;
        B.reserve(6);
        for (auto& o : base) B.push_back(o->action());
        double f = 0;
        for (int k = 0; k < 6; k++) f += (k + 1.0) * fp(vd(B[k].get_val_t(), dom));
        const int nl = B[0].has_der_t(0) ? std::max(1, B[0].get_derivative_lane_count()) : 0;
        std::vector<double> fd(nl, 0.0);
        for (int l = 0; l < nl; l++)
            for (int k = 0; k < 6; k++)
                if (B[k].has_der_t(l)) fd[l] += (k + 1.0) * fp(vd(B[k].get_der_t(l), dom));
        const bool newval = !built || f != fval;
        const bool newder = nl > 0 && (newval || nl != nlanes || fd != fder);
        if (cache_audit_on() && built && !newval) audit_hit(nl, newder);   // round 1363: STAGEB_CACHE_AUDIT=1 (default off)
        if (!newval && !newder) return;
        std::vector<Kadath::Term_eq> T;
        T.reserve(36);
        for (auto& o : jet) T.push_back(o->action());
        if (newval) {
            rebuild(T); fval = f;
            if (std::ofstream* od = cache_audit_dump()) {          // round 1371: every value rebuild's basis
                *od << "REB " << nbuild << " " << ncall << "\n";
                dump_basis(*od, "B", w, rowsec, sc, val, rH);
            }
        }
        if (nl > 0 && newder)
            if (std::ofstream* od = cache_audit_dump()) *od << "LB " << nbuild << " " << ncall << " " << nl << "\n";
        if (nl > 0 && newder) {
            const auto t0 = std::chrono::steady_clock::now();
            const int nrow = static_cast<int>(w.size());
            dval.assign(nrow, std::vector<double>(nl, 0.0));
            for (int l = 0; l < nl; l++) {
                bool any = false;
                for (int a = 0; a < 36; a++) if (T[a].has_der_t(l) && !vd(T[a].get_der_t(l), dom).check_if_zero()) { any = true; break; }
                if (!any) continue;
                for (int a = 0; a < 36; a++) {
                    if (!T[a].has_der_t(l)) continue;
                    const Kadath::Val_domain& d = vd(T[a].get_der_t(l), dom);
                    if (d.check_if_zero()) continue;
                    for (int m = 0; m < NTH; m++) {
                        const double dj = at(d, num[m]);
                        if (dj == 0.0) continue;
                        for (int q = 0; q < nrow; q++) dval[q][l] += G[(static_cast<size_t>(q) * NTH + m) * 36 + a] * dj;
                    }
                }
            }
            fder = fd;
            nlanes = nl;
            nder++;
            tder += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else if (nl == 0) {
            nlanes = 0;
        }
    }
};

class Ope_hz : public Kadath::Ope_eq {
    HZShared* sh;
    int q;
  public:
    Ope_hz(const Kadath::System_of_eqs* s, HZShared* h, int qq) : Kadath::Ope_eq(s, 1, 0), sh(h), q(qq) {}
    Kadath::Term_eq action() const override
    {
        sh->sync();
        Kadath::Term_eq res(dom, sh->val[q]);
        if (sh->nlanes > 0) {
            res.set_der_d(sh->dval[q][0]);
            res.set_derivative_lane_count(sh->nlanes);
            for (int l = 1; l < sh->nlanes; l++) res.set_der_d(l, sh->dval[q][l]);
        }
        return res;
    }
};

// Komar's beta^phi term: pi int_0^pi sin^3 Om(R2) [int_0^{1/R2} u^2 PH Om / PS^4 du] dth, Om = 4 cos QB + sin dt(QB) + 6 J
class Ope_kbphi : public Kadath::Ope_eq {
    std::unique_ptr<Kadath::Ope_eq> oph, ops, oqb, oqt;
    const Kadath::Space* space;
    int d2;
    double J;
    std::vector<double> tq, wt, uq, wu;
    std::vector<std::vector<Kadath::Point>> pu;                  // [theta][u]
    std::vector<Kadath::Point> p2;                               // at R2
  public:
    mutable double last = 0, tcost = 0, fval = std::nan("");
    mutable long ncall = 0, nval = 0;
    mutable std::vector<double> c_om2, c_I, c_PH, c_PS, c_om;     // cached at the last state: per theta, per (theta, u)
    mutable std::vector<double> bphi;                            // beta^phi(R2, theta_i) at the last evaluation
    Ope_kbphi(const Kadath::System_of_eqs* s, const Kadath::Space* sp, int dd, double R2, double JJ, int nth = 64, int nu = 48)
        : Kadath::Ope_eq(s, dd, 0), space(sp), d2(dd), J(JJ)
    {
        auto ope = [&](const char* ex) {
            char nrm[Kadath::LMAX];
            Kadath::trim_spaces(nrm, ex);
            return std::unique_ptr<Kadath::Ope_eq>(s->give_ope(d2, nrm));
        };
        oph = ope(FNAME[1]); ops = ope(FNAME[0]); oqb = ope("QB"); oqt = ope("dt(QB)");     // round 357: FNAME
        gauss(nth, 0.0, M_PI, tq, wt);
        gauss(nu, 0.0, 1.0 / R2, uq, wu);
        auto pt = [&](double r, double t) {
            Kadath::Point M(2);
            M.set(1) = r * std::sin(t);
            M.set(2) = r * std::cos(t);
            return space->get_domain(d2)->absol_to_num(M);
        };
        pu.assign(nth, {});
        for (int i = 0; i < nth; i++) {
            p2.push_back(pt(R2, tq[i]));
            for (int k = 0; k < nu; k++) pu[i].push_back(pt(1.0 / uq[k], tq[i]));
        }
    }
    // round 1363 (STAGEB_CACHE_AUDIT=1, default off): at a value-cache hit, the value and every lane recomputed from FRESH point values of
    // the current inputs (the cached arrays untouched), against what the solver used (cached value; lanes built on the cached arrays)
    mutable long naudit = 0;
    void audit_kb(const Kadath::Term_eq& TH, const Kadath::Term_eq& TS, const Kadath::Term_eq& TB, const Kadath::Term_eq& TT,
                  const Kadath::Val_domain& ph, const Kadath::Val_domain& ps, const Kadath::Val_domain& qb, const Kadath::Val_domain& qt,
                  int nl, const std::vector<double>* used) const
    {
        naudit++;
        const int nth = static_cast<int>(tq.size()), nu = static_cast<int>(uq.size());
        std::vector<double> om2(nth, 0.0), I(nth, 0.0), PHv(static_cast<size_t>(nth) * nu), PSv(PHv.size()), omv(PHv.size());
        double lastf = 0;
        for (int i = 0; i < nth; i++) {
            const double sn = std::sin(tq[i]), c = std::cos(tq[i]);
            om2[i] = 4 * c * at(qb, p2[i]) + sn * at(qt, p2[i]) + 6 * J;
            for (int k = 0; k < nu; k++) {
                const Kadath::Point& p = pu[i][k];
                const size_t ik = static_cast<size_t>(i) * nu + k;
                PHv[ik] = at(ph, p); PSv[ik] = at(ps, p); omv[ik] = 4 * c * at(qb, p) + sn * at(qt, p) + 6 * J;
                I[i] += wu[k] * uq[k] * uq[k] / std::pow(PSv[ik], 4) * PHv[ik] * omv[ik];
            }
            lastf += M_PI * wt[i] * sn * sn * sn * om2[i] * I[i];
        }
        std::ostringstream ls;
        for (int l = 0; l < nl; l++) {
            const Kadath::Val_domain* dH = TH.has_der_t(l) && !vd(TH.get_der_t(l), d2).check_if_zero() ? &vd(TH.get_der_t(l), d2) : nullptr;
            const Kadath::Val_domain* dS = TS.has_der_t(l) && !vd(TS.get_der_t(l), d2).check_if_zero() ? &vd(TS.get_der_t(l), d2) : nullptr;
            const Kadath::Val_domain* dB = TB.has_der_t(l) && !vd(TB.get_der_t(l), d2).check_if_zero() ? &vd(TB.get_der_t(l), d2) : nullptr;
            const Kadath::Val_domain* dT = TT.has_der_t(l) && !vd(TT.get_der_t(l), d2).check_if_zero() ? &vd(TT.get_der_t(l), d2) : nullptr;
            double dvf = 0;
            if (dH || dS || dB || dT)
                for (int i = 0; i < nth; i++) {
                    const double sn = std::sin(tq[i]), c = std::cos(tq[i]);
                    double dI = 0;
                    for (int k = 0; k < nu; k++) {
                        const Kadath::Point& p = pu[i][k];
                        const size_t ik = static_cast<size_t>(i) * nu + k;
                        const double dPH = dH ? at(*dH, p) : 0.0, dPS = dS ? at(*dS, p) : 0.0;
                        const double dom_ = (dB ? 4 * c * at(*dB, p) : 0.0) + (dT ? sn * at(*dT, p) : 0.0);
                        const double g = wu[k] * uq[k] * uq[k] / std::pow(PSv[ik], 4);
                        dI += g * (dPH * omv[ik] + PHv[ik] * dom_ - 4 * PHv[ik] * omv[ik] * dPS / PSv[ik]);
                    }
                    const double dom2 = (dB ? 4 * c * at(*dB, p2[i]) : 0.0) + (dT ? sn * at(*dT, p2[i]) : 0.0);
                    dvf += M_PI * wt[i] * sn * sn * sn * (dom2 * I[i] + om2[i] * dI);
                }
            ls << " L" << l << " " << std::fabs(dvf - (*used)[l]) << "/" << std::fabs(dvf);
        }
        std::cout << "#  CACHEAUDIT KB call " << ncall << " hit " << naudit << ": value |cached - fresh| " << std::setprecision(6) << std::fabs(last - lastf)
                  << " (|fresh| " << std::fabs(lastf) << "); lanes " << nl << " |used - fresh| / |fresh|:" << ls.str() << "\n";
    }
    Kadath::Term_eq action() const override
    {
        const auto t0 = std::chrono::steady_clock::now();
        ncall++;
        const Kadath::Term_eq TH(oph->action()), TS(ops->action()), TB(oqb->action()), TT(oqt->action());
        const Kadath::Val_domain &ph = vd(TH.get_val_t(), d2), &ps = vd(TS.get_val_t(), d2), &qb = vd(TB.get_val_t(), d2),
                                 &qt = vd(TT.get_val_t(), d2);
        const int nth = static_cast<int>(tq.size()), nu = static_cast<int>(uq.size());
        const double f = fp(ph) + 2 * fp(ps) + 3 * fp(qb) + 4 * fp(qt);
        const bool hit_ = (f == fval);                               // round 1363 (STAGEB_CACHE_AUDIT): a value-cache hit
        if (!(f == fval)) {                                      // a new state: the value and the cached point values
            nval++;
            fval = f;
            c_om2.assign(nth, 0.0); c_I.assign(nth, 0.0);
            c_PH.assign(static_cast<size_t>(nth) * nu, 0.0); c_PS = c_PH; c_om = c_PH;
            bphi.assign(nth, 0.0);
            last = 0;
            for (int i = 0; i < nth; i++) {
                const double sn = std::sin(tq[i]), c = std::cos(tq[i]);
                c_om2[i] = 4 * c * at(qb, p2[i]) + sn * at(qt, p2[i]) + 6 * J;
                for (int k = 0; k < nu; k++) {
                    const Kadath::Point& p = pu[i][k];
                    const size_t ik = static_cast<size_t>(i) * nu + k;
                    c_PH[ik] = at(ph, p); c_PS[ik] = at(ps, p); c_om[ik] = 4 * c * at(qb, p) + sn * at(qt, p) + 6 * J;
                    c_I[i] += wu[k] * uq[k] * uq[k] / std::pow(c_PS[ik], 4) * c_PH[ik] * c_om[ik];
                }
                bphi[i] = -c_I[i];
                last += M_PI * wt[i] * sn * sn * sn * c_om2[i] * c_I[i];
            }
        }
        const int nl = TS.has_der_t(0) ? std::max(1, TS.get_derivative_lane_count()) : 0;
        Kadath::Term_eq res(dom, last);
        if (nl > 0) {
            std::vector<double> dv(nl, 0.0);
            for (int l = 0; l < nl; l++) {
                const Kadath::Val_domain* dH = TH.has_der_t(l) && !vd(TH.get_der_t(l), d2).check_if_zero() ? &vd(TH.get_der_t(l), d2) : nullptr;
                const Kadath::Val_domain* dS = TS.has_der_t(l) && !vd(TS.get_der_t(l), d2).check_if_zero() ? &vd(TS.get_der_t(l), d2) : nullptr;
                const Kadath::Val_domain* dB = TB.has_der_t(l) && !vd(TB.get_der_t(l), d2).check_if_zero() ? &vd(TB.get_der_t(l), d2) : nullptr;
                const Kadath::Val_domain* dT = TT.has_der_t(l) && !vd(TT.get_der_t(l), d2).check_if_zero() ? &vd(TT.get_der_t(l), d2) : nullptr;
                if (!dH && !dS && !dB && !dT) continue;
                for (int i = 0; i < nth; i++) {
                    const double sn = std::sin(tq[i]), c = std::cos(tq[i]);
                    double dI = 0;
                    for (int k = 0; k < nu; k++) {
                        const Kadath::Point& p = pu[i][k];
                        const size_t ik = static_cast<size_t>(i) * nu + k;
                        const double dPH = dH ? at(*dH, p) : 0.0, dPS = dS ? at(*dS, p) : 0.0;
                        const double dom_ = (dB ? 4 * c * at(*dB, p) : 0.0) + (dT ? sn * at(*dT, p) : 0.0);
                        const double g = wu[k] * uq[k] * uq[k] / std::pow(c_PS[ik], 4);
                        dI += g * (dPH * c_om[ik] + c_PH[ik] * dom_ - 4 * c_PH[ik] * c_om[ik] * dPS / c_PS[ik]);
                    }
                    const double dom2 = (dB ? 4 * c * at(*dB, p2[i]) : 0.0) + (dT ? sn * at(*dT, p2[i]) : 0.0);
                    dv[l] += M_PI * wt[i] * sn * sn * sn * (dom2 * c_I[i] + c_om2[i] * dI);
                }
            }
            res.set_der_d(dv[0]);
            res.set_derivative_lane_count(nl);
            for (int l = 1; l < nl; l++) res.set_der_d(l, dv[l]);
            if (cache_audit_on() && hit_) audit_kb(TH, TS, TB, TT, ph, ps, qb, qt, nl, &dv);
        } else if (cache_audit_on() && hit_) {
            audit_kb(TH, TS, TB, TT, ph, ps, qb, qt, 0, nullptr);
        }
        tcost += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
};

}  // namespace sbh
