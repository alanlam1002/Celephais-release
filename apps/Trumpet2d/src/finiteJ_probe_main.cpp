/*
 * finiteJ_probe_main.cpp -- A1 rung 0: do the SECTION-4 equations mean, inside
 * Kadath, what they mean in sympy?
 *
 * Before any manufactured solution, the chain that carries it has to be checked
 * against an answer already known: the parser accepting 1.2k-3.6k character
 * strings, dr and dt acting on a Domain_polar_shell, add_cst fields behaving as
 * fields under differentiation, and the emitted text meaning what the sympy
 * expression meant.  Four inherited-and-unexercised pieces, and this project's
 * base rate on those is four wrong in six.
 *
 * THE KNOWN ANSWER is the J = 0 Schwarzschild maximal trumpet, which round 102
 * showed annihilates all six equations symbolically:
 *
 *     PS = R/r,  PH = W R/r,  QF = 0,  BR = C r/R^3,  BT = 0,  QB = 0,  JJ = 0
 *
 * with C = 3 sqrt3 M^2 / 4.  So every def must evaluate to zero here, down to
 * the discretisation floor -- and the same defs on a PERTURBED seed must not,
 * which is the control that stops this from being a test that cannot fail.
 */

#include <algorithm>
#include <functional>

#include <mpi.h>

#include "For_Kadath/Array/headcpp.hpp"
#include "For_Kadath/Base_spectral/base_spectral.hpp"
#include "For_Kadath/Domain/polar.hpp"
#include "For_Kadath/Scalar/scalar.hpp"
#include "For_Kadath/Space/space.hpp"
#include "For_Kadath/System_of_eqs/system_of_eqs.hpp"
#ifdef TRUMPET_BULK2
#include "For_Kadath/Ope_eq/ope_eq.hpp"
#include "For_Kadath/Term_eq/term_eq.hpp"
#include "For_Kadath/Utilities/name_tools.hpp"
#endif

#include "space/space_polar_trumpet.hpp"
// ⚠ TWO EMISSIONS, ONE BINARY EACH.  The generated headers declare the same
// names in namespace Trumpet, so they cannot both be included; and regenerating
// finiteJ_eqs.hpp in place would make every measurement path in the record
// seven-unknown overnight.  TRUMPET_CHI_UNKNOWN selects the seven-unknown
// emission and builds a SEPARATE target, so the six-unknown pipeline -- which is
// the whole record and the permanent cross-check -- is untouched.
#if defined(TRUMPET_CHI_UNKNOWN) && defined(TRUMPET_Q_REGULAR)
#error "TRUMPET_CHI_UNKNOWN and TRUMPET_Q_REGULAR are separate emissions"
#endif
#ifdef TRUMPET_CHI_UNKNOWN
#include "src/finiteJ_eqs_chi.hpp"
#elif defined(TRUMPET_BULK2) && defined(TRUMPET_SEXP) && defined(TRUMPET_EQREG) && defined(TRUMPET_C3)
// ⚠ Round 410 (research round 858, V2): the hybrid's regular-E_q emission WITH the C3 twist terms -- E_q's regular twist group at eta = +1
// (bOmw = Omw psibar; finiteJ_system.eqreg_source selects it on the C3 source) -- scripts/finiteJ_emit.py --q-regular --c3 --s-expand
// --eq-regular --r-into-square D0080 (TH2_DRVT_FIX=1; D0080 = sxqr's D0081 renumbered).  Own binary only (finiteJ_probe_bulk2_v2).
#include "src/finiteJ_eqs_qreg_drvt_r2k_sxqrc3.hpp"
#elif defined(TRUMPET_BULK2) && defined(TRUMPET_SEXP) && defined(TRUMPET_EQREG)
// ⚠ Round 393 (research rounds 810-811, A PROBE): the product-rule baseline with E_q's twist group in the REGULAR form (no explicit
// 1/sin^4: QB and divsint(BT) directly; scripts/finiteJ_emit.py --q-regular --s-expand --eq-regular --r-into-square D0081), so the q row
// can be registered UNWEIGHTED in theta (--eqfn-plain).  Own binary only (finiteJ_probe_bulk2_sxqr).
#include "src/finiteJ_eqs_qreg_drvt_r2k_sxqr.hpp"
#elif defined(TRUMPET_BULK2) && defined(TRUMPET_SEXP) && defined(TRUMPET_C3)
// ⚠ Round 390 (research round 804 task 4, A PROBE): bulk2's emission with BOTH the product-rule S and the C3 twist terms
// (scripts/finiteJ_emit.py --q-regular --c3 --s-expand --r-into-square D0080, TH2_DRVT_FIX=1).  Own binary only
// (finiteJ_probe_bulk2_sxc3); BULK rows only -- the throat rows are the production module (no C3: its re-emission is stage D's).
#include "src/finiteJ_eqs_qreg_drvt_r2k_sxc3.hpp"
#elif defined(TRUMPET_BULK2) && defined(TRUMPET_SEXP)
// ⚠ Round 385 (research round 793 task 1, A PROBE): bulk2's emission with S = rho beta.grad chi by the product rule (no derivative of
// a formed chi; scripts/finiteJ_emit.py --q-regular --s-expand --r-into-square D0081, TH2_DRVT_FIX=1).  Own binary only
// (finiteJ_probe_bulk2_sx); current (non-C3) twist terms; throat rows the production module.
#include "src/finiteJ_eqs_qreg_drvt_r2k_sx.hpp"
#elif defined(TRUMPET_BULK2) && defined(TRUMPET_C3)
// ⚠ Round 384 (research round 791, ruling H2 PREPARED -- NOT ADOPTED): bulk2's emission with the C3 twist terms
// (scripts/finiteJ_emit.py --q-regular --c3 --r-into-square D0080, TH2_DRVT_FIX=1; D0080 is round 333's D0081 renumbered).
// Its own binary only (finiteJ_probe_bulk2_c3); the throat rows are NOT re-emitted (they are the production throat module).
#include "src/finiteJ_eqs_qreg_drvt_r2k_c3.hpp"
#elif defined(TRUMPET_BULK2)
// ⚠ Round 335 (research round 664, step 2): the q-regular D_r V^th emission with D0081 re-emitted as (r^2 K)^2
// (scripts/finiteJ_emit.py --q-regular --r-into-square D0081, TH2_DRVT_FIX=1).  Its own binary only.
#include "src/finiteJ_eqs_qreg_drvt_r2k.hpp"
#elif defined(TRUMPET_Q_REGULAR) && defined(TRUMPET_DRVT_FIX)
// ⚠ Round 307: the q-regular emission with D_r V^th = d_r V^th + V^th/r
// (scripts/throat_th2.py, TH2_DRVT_FIX=1).  Its own binary only.
#include "src/finiteJ_eqs_qreg_drvt.hpp"
#elif defined(TRUMPET_Q_REGULAR)
// ⚠ Round 279: q = sin^2(theta) q~ in BOTH emissions; the unknown QF is q~.
#include "src/finiteJ_eqs_qreg.hpp"
#else
#include "src/finiteJ_eqs.hpp"
#endif
#if defined(TRUMPET_Q_REGULAR) && defined(TRUMPET_DRVT_FIX_THROAT)
// ⚠ Round 309: the throat rows emitted from deep5/deep6 regenerated with TH2_DRVT_FIX=1
// (throat_emit.py --q-regular --grade1-replace --maximality --grade2-u2).  Own binary only.
#include "src/throatth_eqs_qreg_drvt.hpp"
#elif defined(TRUMPET_Q_REGULAR)
#include "src/throatth_eqs_qreg.hpp"
#else
#include "src/throatth_eqs.hpp"
#endif
#include "Trumpet1d/src/table_io.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <map>
#ifdef TRUMPET_BULK2
#include <set>
#endif
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using Kadath::Array;
using Kadath::Dim_array;
using Kadath::Index;
using Kadath::Point;
using Kadath::Scalar;
using Kadath::System_of_eqs;
using Kadath::Val_domain;

// ⚠ eq_list / eq_int_list are PROTECTED in System_of_eqs and have no accessor.
// A pointer-to-member formed through a derived class reads them without
// touching the library (round 279's --dump-rowmeta needs eq_index -> name).
struct EqListPeek : Kadath::System_of_eqs {
    using L = std::vector<std::tuple<std::string, int, int>>;
    static const L& eqs(const Kadath::System_of_eqs& s)
    { return s.*(&EqListPeek::eq_list); }
    static const L& eqints(const Kadath::System_of_eqs& s)
    { return s.*(&EqListPeek::eq_int_list); }
    static L& eqints_mut(Kadath::System_of_eqs& s)
    { return s.*(&EqListPeek::eq_int_list); }
};

#ifdef TRUMPET_BULK2
// ⚠ ROUND 336 (research round 665, step 3b): the HORIZON ROWS at r_H.  A row is ONE Eq_int whose parts are
// w_m * (Ope_point(X at (x_H, th_m)) - v0_m)  -- Kadath's own point evaluation (round 336 step 3a: value / dr / Jacobian
// column exact at interior points), scaled and shifted by Ope_wscale.  Eq_int sums its parts.  System_of_eqs has no public way to add a multi-part Eq_int, so the protected members are reached through a
// pointer-to-member formed in a derived class, as EqListPeek does -- nothing in the library is touched.
class Ope_wscale : public Kadath::Ope_eq {
    double w, v0;
  public:
    Ope_wscale(const Kadath::System_of_eqs* s, double ww, Kadath::Ope_eq* so, double vv0 = 0.0)
        : Kadath::Ope_eq(s, so->get_dom(), 1), w(ww), v0(vv0) { parts[0].reset(so); }
    Kadath::Term_eq action() const override
    {
        Kadath::Term_eq t(parts[0]->action());
        Kadath::Term_eq res(dom, w * (t.get_val_d() - v0));
        const int nl = t.get_derivative_lane_count();
        if (t.has_der_d(0)) res.set_der_d(w * t.get_der_d());
        res.set_derivative_lane_count(nl);
        for (int lane = 1; lane < nl; ++lane)
            if (t.has_der_d(lane)) res.set_der_d(lane, w * t.get_der_d(lane));
        return res;
    }
};
struct EqIntAdd : Kadath::System_of_eqs {
    static void add_sum(Kadath::System_of_eqs& s, int dom, const std::string& label,
                        const std::vector<Kadath::Ope_eq*>& ops)
    {
        (s.*(&EqIntAdd::eq_int_list)).push_back(std::make_tuple(label, dom, -1));
        (s.*(&EqIntAdd::ensure_eq_int_slot))();
        auto& eqi = s.*(&EqIntAdd::eq_int);
        int& nei = s.*(&EqIntAdd::neq_int);
        eqi[nei].reset(new Kadath::Eq_int(static_cast<int>(ops.size())));
        for (std::size_t k = 0; k < ops.size(); k++)
            eqi[nei]->set_part(static_cast<int>(k), ops[k]);
        nei++;
        s.*(&EqIntAdd::nbr_conditions) = -1;
    }
};
#endif
#ifdef TRUMPET_BULK2
// ⚠ ROUND 345 (research round 675): STAGE B, sub-step (iii).  The nonlinear throat expansion (scripts/stageB_codegen.py
// -> stageB_gen.hpp, generated; stageB_eval.hpp, hand-written) as ONE shared evaluator read by many app-side Opes:
// each throat row and each matching row's throat part is an Ope_sb returning one entry of the evaluator's output and,
// in every derivative lane, sum_q dOut/du_q * der(u_q) over the stage-B scalar unknowns.  Values are recomputed when
// the unknowns change; the Jacobian (analytic for the throat rows, a complex step for the matching) only when a lane
// carries a nonzero derivative of a stage-B unknown.
#include "stageB_eval.hpp"
#ifdef TRUMPET_STAGEB_LIN
// code round 463 part 20 (research round 1005, N3b): the linearised external (Mellin) throat in place of the generated one -- its own target
#include "stageB_lin.hpp"
#define SBE_EVAL sbe::LinEval
#elif defined(TRUMPET_STAGEB_MELLIN)
// code round 463 M4d (research rounds 1034, 1040): the Mellin throat as native stage-B unknowns -- its own target
#include "stageB_mellin.hpp"
#define SBE_EVAL sbe::MellinEval
#else
#define SBE_EVAL sbe::Eval
#endif
#include "stageB_horizon.hpp"     // round 347: sub-step (iv), the live horizon rows and Komar's beta^phi
#include "stageB_regq_kadath.hpp"  // round 1377 (SOLVER_S10, side build): the regularized d2 q-test block, --regq (default off)
#include "pv2_ops.hpp"            // round 357: puncture v2 phase 2a -- the expm1 user operator (`expmone`) and its gate
struct SBShared {
    SBE_EVAL ev;
    double Jv;
    const Kadath::System_of_eqs* sys = nullptr;
    int base = 0;
    std::vector<const Kadath::Term_eq*> terms;
    std::vector<double> u, rv, mv, Jr, Jm;
    bool hv = false, hj = false;
    long nval = 0, njac = 0;
    double tv = 0, tj = 0;
    // ⚠ ROUND 349 (research round 680, STAGE_B_SPEC section 11): --stageB-xform FILE, the throat unknowns in matching-visible
    // coordinates.  The Kadath scalars are then y, the amplitudes u = uref + M y (M fixed, built at the J = 0 fitted seed by
    // scripts/stageB_xform.py); the evaluator still sees u, its Jacobians are chained, Jr M and Jm M.  Without the flag y = u.
    bool xf = false;
    std::vector<double> y, M, Minv, uref, JrM, JmM;
    SBShared(const std::string& p, double J) : ev(p), Jv(J) {}
    void read_xform(const std::string& path)
    {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("--stageB-xform: cannot read " + path);
        std::string tag; int n = 0;
        in >> tag >> n;
        if (tag != "XFORM" || n != ev.NU) throw std::runtime_error("--stageB-xform: expected XFORM " + std::to_string(ev.NU));
        const size_t NN = static_cast<size_t>(n) * n;
        uref.resize(n); M.resize(NN); Minv.resize(NN);
        in >> tag; for (int q = 0; q < n; q++) in >> uref[q];
        in >> tag; for (size_t k = 0; k < NN; k++) in >> M[k];
        in >> tag; for (size_t k = 0; k < NN; k++) in >> Minv[k];
        if (!in) throw std::runtime_error("--stageB-xform: truncated " + path);
        xf = true;
    }
    // the Kadath seed: y0 = Minv (u0 - uref) with the transform, u0 otherwise
    std::vector<double> kadath_seed() const
    {
        const int NU = ev.NU;
        std::vector<double> s(NU);
        for (int q = 0; q < NU; q++) s[q] = ev.unk[q].u0;
        if (!xf) return s;
        std::vector<double> y0(NU, 0.0);
        for (int a = 0; a < NU; a++) {
            double acc = 0.0;
            for (int q = 0; q < NU; q++) acc += Minv[static_cast<size_t>(a) * NU + q] * (s[q] - uref[q]);
            y0[a] = acc;
        }
        return y0;
    }
    void bind(const Kadath::System_of_eqs* s, int b)
    {
        sys = s; base = b; terms.resize(ev.NU);
        for (int q = 0; q < ev.NU; q++) terms[q] = s->give_term_double(base + q, 0);
    }
    void sync()
    {
        const int NU = ev.NU;
        bool same = static_cast<int>(y.size()) == NU;
        if (same)
            for (int q = 0; q < NU; q++) if (terms[q]->get_val_d() != y[q]) { same = false; break; }
        if (!same) {
            y.resize(NU);
            for (int q = 0; q < NU; q++) y[q] = terms[q]->get_val_d();
            if (!xf) u = y;
            else {
                u.assign(NU, 0.0);
                for (int q = 0; q < NU; q++) {
                    double acc = uref[q];
                    const double* mq = &M[static_cast<size_t>(q) * NU];
                    for (int a = 0; a < NU; a++) acc += mq[a] * y[a];
                    u[q] = acc;
                }
            }
            hv = hj = false;
        }
        if (!hv) { ev.values(u, Jv, rv, mv); hv = true; nval++; tv += ev.tval + ev.tmatch; }
    }
    static void chainM(const std::vector<double>& A, int nr, const std::vector<double>& Mm, int NU, std::vector<double>& out)
    {
        out.assign(static_cast<size_t>(nr) * NU, 0.0);
        for (int r = 0; r < nr; r++) {
            const double* ar = &A[static_cast<size_t>(r) * NU];
            double* o = &out[static_cast<size_t>(r) * NU];
            for (int q = 0; q < NU; q++) {
                const double v = ar[q];
                if (v == 0.0) continue;
                const double* mq = &Mm[static_cast<size_t>(q) * NU];
                for (int a = 0; a < NU; a++) o[a] += v * mq[a];
            }
        }
    }
    void needjac()
    {
        if (hj) return;
        ev.jacobian(u, Jv, Jr, Jm); hj = true; njac++; tj += ev.tjac;
        if (xf) {
            chainM(Jr, ev.NROW, M, ev.NU, JrM); Jr.swap(JrM);
            chainM(Jm, ev.NMK, M, ev.NU, JmM); Jm.swap(JmM);
        }
    }
    // the stage-B unknowns: index, type, key, slot, u, the data's seed u0, the Kadath scalar (y; = u without the transform)
    void write_sb(const std::string& path)
    {
        sync();
        std::ofstream fs(path);
        fs << std::setprecision(17);
        for (int q = 0; q < ev.NU; q++)
            fs << q << " " << ev.unk[q].t << " " << ev.unk[q].key << " " << ev.unk[q].ia << " " << u[q] << " " << ev.unk[q].u0
               << " " << y[q] << "\n";
    }
};
class Ope_sb : public Kadath::Ope_eq {
    SBShared* sh;
    int out;
    bool match;
    double sign;
  public:
    Ope_sb(const Kadath::System_of_eqs* s, SBShared* h, int o, bool m, double sg)
        : Kadath::Ope_eq(s, 0, 0), sh(h), out(o), match(m), sign(sg) {}
    Kadath::Term_eq action() const override
    {
        sh->sync();
        const double v = sign * (match ? sh->mv[out] : sh->rv[out]);
        Kadath::Term_eq res(dom, v);
        const Kadath::Term_eq* t0 = sh->terms[0];
        if (!t0->has_der_d(0)) return res;
        const int nl = std::max(1, t0->get_derivative_lane_count());
        double d[Kadath::Term_eq::max_derivative_lanes] = {0.0};
        const int NU = sh->ev.NU;
        for (int q = 0; q < NU; q++) {
            const Kadath::Term_eq* tq = sh->terms[q];
            for (int lane = 0; lane < nl; lane++) {
                if (!tq->has_der_d(lane)) continue;
                const double dq = lane == 0 ? tq->get_der_d() : tq->get_der_d(lane);
                if (dq == 0.0) continue;
                sh->needjac();
                d[lane] += (match ? sh->Jm : sh->Jr)[static_cast<size_t>(out) * NU + q] * dq;
            }
        }
        res.set_der_d(sign * d[0]);
        res.set_derivative_lane_count(nl);
        for (int lane = 1; lane < nl; ++lane) res.set_der_d(lane, sign * d[lane]);
        return res;
    }
};
// ⚠ ROUND 357 (research round 703): the puncture formulation's delta-M THROAT ROW, c . y over the stage-B Kadath scalars
// (c: scripts/stageB_dm.py, stage A's analytic dM direction in the section-11 coordinates, unit length) -- linear, so its
// value and every derivative lane are the same contraction.
class Ope_dm : public Kadath::Ope_eq {
    SBShared* sh;
    std::vector<double> c;
  public:
    Ope_dm(const Kadath::System_of_eqs* s, SBShared* h, std::vector<double> cc) : Kadath::Ope_eq(s, 0, 0), sh(h), c(std::move(cc)) {}
    Kadath::Term_eq action() const override
    {
        const int NU = sh->ev.NU;
        double v = 0.0;
        for (int q = 0; q < NU; q++) v += c[q] * sh->terms[q]->get_val_d();
        Kadath::Term_eq res(dom, v);
        const Kadath::Term_eq* t0 = sh->terms[0];
        if (!t0->has_der_d(0)) return res;
        const int nl = std::max(1, t0->get_derivative_lane_count());
        double d[Kadath::Term_eq::max_derivative_lanes] = {0.0};
        for (int q = 0; q < NU; q++)
            for (int lane = 0; lane < nl; lane++)
                if (sh->terms[q]->has_der_d(lane))
                    d[lane] += c[q] * (lane == 0 ? sh->terms[q]->get_der_d() : sh->terms[q]->get_der_d(lane));
        res.set_der_d(d[0]);
        res.set_derivative_lane_count(nl);
        for (int lane = 1; lane < nl; ++lane) res.set_der_d(lane, d[lane]);
        return res;
    }
};
// ⚠ ROUND 347 (research round 678, STAGE_B_SPEC section 9): the J = 0 DEFECT CORRECTION.  b0 = F(x_seed; 0), stored by a
// J = 0 run (--defect-store FILE), subtracted by every later run (--defect FILE):
//   bulk rows           (lhs) - DQ<EQ>x<dom> = 0, DQ a constant field holding the seed's own VALUES of lhs (read through a
//                       def of the same text): Kadath subtracts in configuration space, so at the seed the row is EXACTLY 0;
//   interfaces / outer  F - DCI<F>, dr(F) - DCID<F> (the seed's own values of F and dr F in every domain);
//   every Eq_int row    one more part, the constant -b0 (summed last: fl(v - v) = 0), derivative 0.
// Constants carry a zero derivative, so the Jacobian is unchanged entry by entry.
class Ope_const : public Kadath::Ope_eq {
    double v;
  public:
    Ope_const(const Kadath::System_of_eqs* s, int dom, double vv) : Kadath::Ope_eq(s, dom, 0), v(vv) {}
    Kadath::Term_eq action() const override
    {
        Kadath::Term_eq res(dom, v);
        res.set_der_d(0.0);
        return res;
    }
};
struct EqIntPeek : Kadath::Eq_int {
    static std::vector<std::unique_ptr<Kadath::Ope_eq>>& parts_of(Kadath::Eq_int& e) { return e.*(&EqIntPeek::parts); }
    static int& nope_of(Kadath::Eq_int& e) { return e.*(&EqIntPeek::n_ope); }
};
struct SysPeek : Kadath::System_of_eqs {
    static Kadath::Eq_int& eqint(Kadath::System_of_eqs& s, int i) { return *((s.*(&SysPeek::eq_int))[i]); }
    static int neqint(Kadath::System_of_eqs& s) { return s.*(&SysPeek::neq_int); }
    static std::string eqint_label(Kadath::System_of_eqs& s, int i) { return std::get<0>((s.*(&SysPeek::eq_int_list))[i]); }
};
struct DefectData {
    std::map<std::string, std::vector<double>> fld;      // "V EQ d", "I F d", "D F d" -> values in Index order
    std::vector<std::pair<std::string, double>> eqint;  // per Eq_int row: (label, b0)
    bool ok = false;
    void read(const std::string& path)
    {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("--defect: cannot read " + path);
        std::string t;
        while (in >> t) {
            if (t == "V" || t == "I" || t == "D") {
                std::string nm; int d, n; in >> nm >> d >> n;
                std::vector<double>& v = fld[t + " " + nm + " " + std::to_string(d)];
                v.resize(n);
                for (double& x : v) in >> x;
            } else if (t == "E") {
                int i; double b; std::string lab; in >> i >> b; std::getline(in, lab);
                if (i != static_cast<int>(eqint.size())) throw std::runtime_error("--defect: Eq_int rows out of order");
                eqint.emplace_back(lab.size() > 1 ? lab.substr(1) : std::string(), b);
            } else throw std::runtime_error("--defect: unknown record " + t);
        }
        ok = true;
    }
};

// ⚠ ROUND 351 (research round 683): --lsolve MODE, an app-side Newton step replacing do_newton's linear solve only.
// The residual (sec_member) and the Jacobian's columns (do_col_J, column c on rank c mod nproc, after
// reset_do_col_J_cache) as do_newton builds them; the columns gathered on rank 0; the dense system solved there with
// LAPACK; the step broadcast and applied by the same two calls as do_newton (Space::xx_to_vars_variable_domains,
// System_of_eqs::xx_to_vars_delta: var -= X).  MODE:
//   plain   dgetrf / dgetrs (partial pivoting), no scaling -- the control of this path against Kadath's pdgesv
//   equil   two-sided (Ruiz) equilibration, every factor a power of two (exact): rows and columns to unit max norm,
//           A_s = R A C, solve A_s z = R b, X = C z
//   refine  iterative refinement: r = b - A X with every product accumulated in long double, A d = r by the same
//           factorisation, X += d, NREF (= 3) times
//   equil+refine  both
// Every mode also records READ (a): the smallest singular triplet (sigma, u, v) of the ROW-equilibrated Jacobian
// (rows to unit max, as rounds 350's spectra), by inverse iteration on its own LU (B^T w = v, B v' = w; u = w / |w|,
// sigma = 1 / |w|); the scaled residual's projection on u (the RESIDUAL's share of the step along v, (u.R0 b) / sigma --
// algebraically v.B^-1 R0 b through the same LU, so it is not an independent check of v.X) and the applied step's on v;
// with refinement, the correction's component along v (the first solve's error along v).  And the 1-norm reciprocal
// condition (dgecon) of the matrix factorised.
extern "C" {
void dgetrf_(const int*, const int*, double*, const int*, int*, int*);
void dgetrs_(const char*, const int*, const int*, const double*, const int*, const int*, double*, const int*, int*);
void dgecon_(const char*, const int*, const double*, const int*, const double*, double*, double*, int*, int*);
double dlange_(const char*, const int*, const int*, const double*, const int*, double*);
}
struct LsolveStats { double rcond_plain = 0, rcond_used = 0, lin0 = 0, lin1 = 0, sigma = 0, ub = 0, bnorm = 0, vx = 0, xnorm = 0,
                     vpred = 0, srow = 0, vdref = 0, dref = 0; int nref = 0; };
// round 352: the steps applied and sigma_min at each step's state (for --probe-after's rewind)
static std::vector<std::vector<double>> g_lsolve_X;
static std::vector<double> g_lsolve_sigma;
static bool app_newton(Kadath::System_of_eqs& syst, const std::string& mode, double prec, double& err, int it, int rank)
{
    int nproc = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    const bool equil = mode == "equil" || mode == "equil+refine", refine = mode == "refine" || mode == "equil+refine";
    if (!equil && !refine && mode != "plain") throw std::runtime_error("--lsolve: unknown mode " + mode);
    const Kadath::Array<double> sec(syst.sec_member());
    const int n = syst.get_nbr_unknowns(), m = sec.get_size(0);
    if (m != n) throw std::runtime_error("--lsolve: not square");
    err = 0.0;
    for (int r = 0; r < m; r++) err = std::max(err, std::fabs(sec(r)));
    if (rank == 0) std::cout << "#  lsolve step " << it << " (" << mode << "): max|resid| before " << std::setprecision(10) << err << "\n";
    if (err < prec) return true;
    // the columns
    const auto t0 = std::chrono::steady_clock::now();
    syst.reset_do_col_J_cache();
    std::vector<double> mine;
    for (int c = rank; c < n; c += nproc) {
        Kadath::Array<double> col(syst.do_col_J(c));
        for (int r = 0; r < m; r++) mine.push_back(col(r));
    }
    std::vector<double> A;                                           // column-major, rank 0
    if (rank == 0) {
        A.assign(static_cast<size_t>(n) * m, 0.0);
        for (int p = 0; p < nproc; p++) {
            std::vector<double> buf;
            const int cnt = p < n ? (n - p + nproc - 1) / nproc : 0;
            if (p == 0) buf.swap(mine);
            else {
                buf.resize(static_cast<size_t>(cnt) * m);
                if (cnt) MPI_Recv(buf.data(), cnt * m, MPI_DOUBLE, p, 351, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            for (int a = 0; a < cnt; a++)
                std::memcpy(&A[static_cast<size_t>(p + a * nproc) * m], &buf[static_cast<size_t>(a) * m], sizeof(double) * m);
        }
    } else if (!mine.empty()) {
        MPI_Send(mine.data(), static_cast<int>(mine.size()), MPI_DOUBLE, 0, 351, MPI_COMM_WORLD);
    }
    const double tasm = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Kadath::Array<double> X(n);
    LsolveStats st;
    if (rank == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        const size_t NN = static_cast<size_t>(n) * n;
        std::vector<double> b(n);
        for (int r = 0; r < n; r++) b[r] = sec(r);
        auto Aat = [&](int r, int c) -> double& { return A[static_cast<size_t>(c) * n + r]; };
        auto pow2 = [](double s) { int e; std::frexp(s, &e); return std::ldexp(1.0, e - 1); };   // largest 2^k <= s
        int info = 0;
        std::vector<double> work(4 * static_cast<size_t>(n));
        std::vector<int> iwork(n);
        auto rcond_of = [&](const std::vector<double>& LU, double anorm) {
            double rc = 0; int inf = 0;
            dgecon_("1", &n, LU.data(), &n, &anorm, &rc, work.data(), iwork.data(), &inf);
            return rc;
        };
        // READ (a) and the plain condition: the row-equilibrated B = R0 A, its LU
        std::vector<double> R0(n, 0.0);
        for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) R0[r] = std::max(R0[r], std::fabs(Aat(r, c)));
        for (int r = 0; r < n; r++) R0[r] = R0[r] > 0 ? 1.0 / R0[r] : 1.0;
        std::vector<double> B(NN);
        for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) B[static_cast<size_t>(c) * n + r] = R0[r] * Aat(r, c);
        std::vector<int> pB(n);
        dgetrf_(&n, &n, B.data(), &n, pB.data(), &info);
        {
            std::vector<double> v(n), w(n);
            for (int i = 0; i < n; i++) v[i] = std::sin(1.0 + 0.37 * i);
            double nv = 0; for (double x : v) nv += x * x; nv = std::sqrt(nv); for (double& x : v) x /= nv;
            const int one = 1;
            double nw = 1;
            for (int k = 0; k < 30; k++) {
                w = v;
                dgetrs_("T", &n, &one, B.data(), &n, pB.data(), w.data(), &n, &info);        // B^T w = v
                nw = 0; for (double x : w) nw += x * x; nw = std::sqrt(nw);
                v = w;
                dgetrs_("N", &n, &one, B.data(), &n, pB.data(), v.data(), &n, &info);        // B v' = w
                nv = 0; for (double x : v) nv += x * x; nv = std::sqrt(nv); for (double& x : v) x /= nv;
            }
            w = v;
            dgetrs_("T", &n, &one, B.data(), &n, pB.data(), w.data(), &n, &info);
            nw = 0; for (double x : w) nw += x * x; nw = std::sqrt(nw);
            st.sigma = 1.0 / nw;
            double ub = 0, bn = 0;
            for (int i = 0; i < n; i++) { ub += (w[i] / nw) * R0[i] * b[i]; bn += (R0[i] * b[i]) * (R0[i] * b[i]); }
            st.ub = ub; st.bnorm = std::sqrt(bn); st.vpred = ub / st.sigma;
            mine.assign(v.begin(), v.end());                              // keep v for after the solve
            double bn1 = 0;
            for (int c = 0; c < n; c++) { double s = 0; for (int r = 0; r < n; r++) s += std::fabs(R0[r] * Aat(r, c)); bn1 = std::max(bn1, s); }
            st.srow = bn1;                                                // ||R0 A||_1
        }
        // the matrix factorised for the step
        std::vector<double> Rs(n, 1.0), Cs(n, 1.0);
        if (equil) {
            for (int sweep = 0; sweep < 20; sweep++) {
                std::vector<double> rm(n, 0.0), cm(n, 0.0);
                for (int c = 0; c < n; c++)
                    for (int r = 0; r < n; r++) {
                        const double a = std::fabs(Rs[r] * Aat(r, c) * Cs[c]);
                        rm[r] = std::max(rm[r], a); cm[c] = std::max(cm[c], a);
                    }
                double dev = 0;
                for (int i = 0; i < n; i++) {
                    if (rm[i] > 0) Rs[i] /= pow2(std::sqrt(rm[i]));
                    if (cm[i] > 0) Cs[i] /= pow2(std::sqrt(cm[i]));
                    dev = std::max({dev, std::fabs(std::log2(std::max(rm[i], 1e-300))), std::fabs(std::log2(std::max(cm[i], 1e-300)))});
                }
                if (dev <= 1.0) break;
            }
        }
        std::vector<double> LU(NN);
        for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) LU[static_cast<size_t>(c) * n + r] = Rs[r] * Aat(r, c) * Cs[c];
        const double anorm_used = dlange_("1", &n, &n, LU.data(), &n, work.data());
        std::vector<int> piv(n);
        dgetrf_(&n, &n, LU.data(), &n, piv.data(), &info);
        if (info != 0) throw std::runtime_error("--lsolve: dgetrf info " + std::to_string(info));
        st.rcond_used = rcond_of(LU, anorm_used);
        if (equil) {                                                      // the unscaled matrix's condition, for comparison
            std::vector<double> P(A);
            const double an = dlange_("1", &n, &n, P.data(), &n, work.data());
            std::vector<int> pp(n);
            dgetrf_(&n, &n, P.data(), &n, pp.data(), &info);
            st.rcond_plain = rcond_of(P, an);
        } else st.rcond_plain = st.rcond_used;
        const int one = 1;
        auto solve = [&](const std::vector<double>& rhs, std::vector<double>& x) {
            std::vector<double> z(n);
            for (int i = 0; i < n; i++) z[i] = Rs[i] * rhs[i];
            dgetrs_("N", &n, &one, LU.data(), &n, piv.data(), z.data(), &n, &info);
            x.resize(n);
            for (int i = 0; i < n; i++) x[i] = Cs[i] * z[i];
        };
        auto linres = [&](const std::vector<double>& x, std::vector<double>& r) {   // r = b - A x, long double
            std::vector<long double> acc(n);
            for (int i = 0; i < n; i++) acc[i] = b[i];
            for (int c = 0; c < n; c++) {
                const long double xc = x[c];
                const double* col = &A[static_cast<size_t>(c) * n];
                for (int i = 0; i < n; i++) acc[i] -= static_cast<long double>(col[i]) * xc;
            }
            r.resize(n);
            double mx = 0;
            for (int i = 0; i < n; i++) { r[i] = static_cast<double>(acc[i]); mx = std::max(mx, std::fabs(r[i] * R0[i])); }
            return mx;                                                    // max over rows of |r| / row max |A|
        };
        std::vector<double> x, r, d;
        solve(b, x);
        const std::vector<double> x0 = x;
        st.lin0 = linres(x, r);
        st.lin1 = st.lin0;
        if (refine)
            for (int k = 0; k < 3; k++) {
                solve(r, d);
                for (int i = 0; i < n; i++) x[i] += d[i];
                st.lin1 = linres(x, r);
                st.nref++;
            }
        double vx = 0, xn = 0, vd = 0, dn = 0;
        for (int i = 0; i < n; i++) {
            vx += mine[i] * x[i]; xn += x[i] * x[i];
            vd += mine[i] * (x[i] - x0[i]); dn += (x[i] - x0[i]) * (x[i] - x0[i]);
        }
        st.vdref = vd; st.dref = std::sqrt(dn);
        st.vx = vx; st.xnorm = std::sqrt(xn);
        for (int i = 0; i < n; i++) X.set(i) = x[i];
        const double tsol = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "#  lsolve step " << it << " (" << mode << "): assembly " << tasm << " s, rank-0 linear algebra " << tsol
                  << " s;  rcond(1) plain " << std::setprecision(4) << st.rcond_plain << ", factorised " << st.rcond_used
                  << ";  linear residual (max |b - A X| / row max |A|) " << st.lin0 << " -> " << st.lin1 << " (" << st.nref
                  << " refinements)\n";
        std::cout << "#  lsolve read-a step " << it << ": sigma_min(R0 A) " << std::setprecision(6) << st.sigma << " (||R0 A||_1 "
                  << st.srow << ");  u.(R0 b) " << st.ub << " of |R0 b| " << st.bnorm << ";  v.X " << st.vx << " of |X| " << st.xnorm
                  << ";  u.(R0 b) / sigma " << st.vpred << ";  the refinement's total correction |dX| " << st.dref << ", v.dX "
                  << st.vdref << "\n";
    }
    MPI_Bcast(X.set_data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    {   // round 352: history for --probe-after
        std::vector<double> xs(n);
        for (int i = 0; i < n; i++) xs[i] = X(i);
        g_lsolve_X.push_back(xs);
        g_lsolve_sigma.push_back(rank == 0 ? st.sigma : 0.0);
    }
    int conte = 0;
    syst.get_space().xx_to_vars_variable_domains(&syst, X, conte);
    syst.xx_to_vars_delta(X, conte);
    return false;
}

// ⚠ ROUND 402 (research round 841, LSQ_MATCHING_DESIGN.md): --stageB-lsq, LEAST-SQUARES MATCHING.  Every matching key is
// registered (no drop; with --stageB-mcomb every table row), so the system is m x n with m - n = the old drop count, and the
// Newton step is a Gauss-Newton step: X = argmin || W (A X - F) ||_2 over the MATCHING rows (Eq_int labelled "SBM..."), subject to
// every other row (bulk, interface, outer, throat, orthogonality) imposed EXACTLY -- the bulk eliminated first, the least-squares
// problem confined to the matching interface.  LAPACK dgglse (Householder generalised RQ factorisation).  W = the row
// equilibration (1 / row max |A|, as --lsolve's R0); the columns scaled by powers of two (exact; the solution is invariant).
// The full dense Jacobian is assembled as --lsolve does.  Line search on ||W F||_2 over ALL rows (W fixed at the step's
// Jacobian): alpha = 1, 1/2, 1/4, 1/8, the first that lowers it, else NO step (alpha = 0: at the floor).  The step is applied as
// do_newton's (var -= alpha X).  Without --stageB-lsq nothing here runs.
extern "C" {
void dgglse_(const int*, const int*, const int*, double*, const int*, double*, const int*, double*, double*, double*, double*,
             const int*, int*);
}
// ROUND 403 (research round 843, task 2): --stageB-lsq-w scalefree -- the MATCHING rows' W in stage A's scale-free metric [C0; r_m C1]
// (1 on a C0 row "SBM F d0 kK", r_m on a C1 row "SBM F d1 kK"), times ONE common factor (the median over the matching rows of
// row-max W / scale-free W: it balances the line-search norm against the imposed rows' and does not change the least-squares
// solution).  The imposed rows' W is unchanged (they are imposed exactly; W enters only the line search there).  Default: row max.
static int g_lsq_wmode = 0;                // 0 row max (round 402), 1 scale-free
// ROUND 413 (research round 869, option (a)): --stageB-lsq-impose-qb -- the twist's matching rows ("SBM QB ...") are IMPOSED exactly
// (dgglse's constraint set) instead of least squares; every other matching row stays least squares.  Default off: unchanged.
static bool g_lsq_impose_qb = false;
// ROUND 419 (research round 881, convention R): --stageB-lsq-grades G -- the THROAT rows of grade >= G ("SBT <eq> g<k> ...", k >= G) join
// the least-squares set (row-max W, as the matching): the grade-6/7 rows with the grade-8/9 amplitudes zero, overdetermined and
// inconsistent at the level of the neglected content.  Default off (-1): unchanged.
static int g_lsq_grades = -1;
// ROUND 419 (research round 881 addendum): TRUMPET_TIMERS=1 (env) prints, per least-squares step, the throat evaluator's cumulative cost on
// rank 0 (values / Jacobian calls and seconds; the bulk share of the assembly = assembly - throat Jacobian).  Output only: bitwise-neutral.
static const void* g_sbshared_timers = nullptr;
// ROUND 419 (research round 881 addendum, Newton stop at the least-squares floor): --stageB-lsq-floor-stop W -- the step is AT THE FLOOR when
// the least-squares step's own linear prediction cannot reduce the matching residual (||W (A X - F)||_m > 0.5 ||W F||_m: before the floor it
// is orders smaller); after W consecutive floor steps the solve stops (those W steps are the readings' window).  Default off (-1): unchanged.
static int g_lsq_floor_w = -1;
static double g_lsq_floor_ratio = 0.0;
// ROUND 420 (research round 883, speed-ups to be adopted only if results-neutral; both default off: unchanged):
//   --stageB-lsq-jac-reuse: on a step that follows a floor step (the floor test above), the previous step's assembled Jacobian is reused
//     (a chord step at the floor: the assembly -- ~half of a window step -- is skipped); the floor test is evaluated with the option.
//   (threaded dgglse was tried and NOT kept: mkl_set_num_threads_local / mkl_set_num_threads segfault in dgglse with this MKL (2025.2,
//    gnu_thread; reproduced standalone), omp_set_num_threads has no effect; only a launch-time MKL_NUM_THREADS works -- see LOG round 420.)
static bool g_lsq_jac_reuse = false;
// ROUND 423 (research rounds 888-889): --eq-axis-row -- the AXIS VALUE of the registered EQFN lhs (regular-form E_q, its W and defect,
// i.e. the sum of its theta coefficients: Ope_point at theta = 0) at every radial node of the bulk domains (r = inf skipped), one Eq_int
// "AXQ <d> <i>" each, registered after the --defect store's rows (the store is unchanged) and placed in dgglse's LEAST-SQUARES set (the
// imposed set is unchanged).  Needs --eqfn-plain / --eqfn-hybrid (the regular emission).  Default off: nothing registered.
static bool g_eq_axis_row = false;
// ROUND 440 (research round 929, task 3(i)): --eq-axis-swap -- the STRONG SWAP: in every bulk domain, E_q's axis-limit row (the sum of the
// registered EQFN lhs's theta coefficients at a radial node, Ope_point at theta = 0; Eq_int "AXS <d> <i>") IMPOSED at the interior radial nodes
// (domains 0-1: i = 1..nr-2; domain 2: i = 1..nr-2, r = inf skipped) IN PLACE OF E_q's plain theta-mode-0 rows (the EQFN rows with eq_local_row
// < nr_coef - 2 -- mode-major, checked on the dump), which go to dgglse's least-squares set with weight 0 (dropped).  Counts 31 / 31 / 15 each.
// Needs --eqfn-hybrid and --stageB-lsq.  Default off: nothing registered, nothing reclassified.
static bool g_eq_axis_swap = false;
// ROUND 423 (research round 889, task 3): --stageB-lsq-wd1 F -- the least-squares weight of the MATCHING rows' radial-derivative keys
// ("SBM ... d1 ...") multiplied by F after the row-max W (the value keys keep theirs).  A uniform factor on every least-squares row
// leaves dgglse's minimiser unchanged, so the matching's weight is varied relative to its own value rows.  Default 1: nothing changes.
static double g_lsq_wd1 = 1.0;
// ROUND 424 (research rounds 890-891): --qf-pad2 -- q~ represented with ONE MORE theta mode padded, so that q = sin^2 th q~ is exact within
// the stored modes (Kadath's truncated sin^2 product drops the -1/4 cos 2K th part of q~'s top unknown: axis weight 1 - K^2/2 = -31, the
// Fejer near-null).  Realised without touching the library's unknown count: q~'s top unknown theta mode nt-2 is PINNED to 0 by imposed
// coefficient rows (Eq_int "QP7 d i", registered after the --defect store's rows) on radial coefficients 0..nr-3 of every domain plus nr-2
// in domain 0 -- with the mode's interface / outer rows (5) that is a square homogeneous system, so the mode is identically 0 -- and the
// hybrid's sin^2-weighted mode nt-2 q row is dropped (the plain rows 0..nt-3 stay).  Unknowns unchanged; imposed rows +1 (the least-squares
// freedom 57 -> 56).  Default off: nothing changes.
static bool g_qf_pad2 = false;
// CODE ROUND 463 (research rounds 1363-1365, SOLVER_S5 / S6 realization A, STAGE 2: assembly and rank only; DEFAULT OFF, side build):
// --qf-u2 -- the d2 trial space QF_2 = z^2 H (z = b/r = (1 - x)/2; deg H <= 14 per angular mode k = 0..7), realised EXACTLY as a column map:
// z^2 T_i (i <= 14) is a degree-16 polynomial in x, so it lies in the 17 stored radial slots (S = X^2[:, 0:15] / 4 with X multiplication by
// x - 1 -- no truncation), and Kadath's QF remains the DECODED field, so every row, tangent, Komar term, export and prediction sees QF = z^2 H.
// The new system (the least-squares step's dense system) is J_new = P J T, g_new = P g with T = S on the 8 x 17 QF d2 columns (identity
// elsewhere) and P deleting: the 8 d2 tail rows (Eq_bc "multr(QF) = 0"), the six d2 EQFN radial-index-14 tests of modes k = 1..6 (local row
// k nr' + nr' - 1), and the d2 QP7 pins (QF mode-7 coefficients 0..nr-3); added: 14 pins "QH7 d2 i" on H_7 indices 0..13 (unit rows, the
// same sign as QP7: residual = H_7,i - 0).  With STAGEB_QFU2_DUMP=FILE the new system is written (labels, residual, nonzero Jacobian, T, the
// state's H and its fit residual per mode, the d2 mode-8 pad) and the solve is ENDED WITHOUT A STEP (no Newton update; stage 2).
// --qf-u2-sham: the identical machinery with T = identity and no row edits (S6's identity sham: must reproduce the old system exactly).
static bool g_qf_u2 = false, g_qf_u2_sham = false;
static bool g_regq = false;                                      // round 1377 (SOLVER_S10, author-approved side build): --regq, default off
static Kadath::Scalar* g_qf_scalar = nullptr;
// CODE ROUND 463 (research round 1342, remedy (c), TRIAL): --qf-endpoint-f -- ONE least-squares outer row <F, QF(u = 0)> = 0 on QF in the
// compact domain at u = 1/r = 0, F the seven active QF cosine coefficients of sin^2 7th / sin^2 th (ratio 7:12:10:8:6:4:2, normalized; mode 7,
// pinned by --qf-pad2, weight 0).  Realised as one Eq_int "QFE F" = sum_j w_j QF(x = 1, th_j) over the domain's theta collocation nodes,
// w = F^T (A^T A)^{-1} A^T with A_jk = cos 2k th_j (k = 0..7: exact on QF's eight modes), registered after the QP7 pins (no defect), and put in
// dgglse's least-squares set with production's row-max W.  Default off: nothing registered, nothing reclassified.
static bool g_qf_endF = false;
// CODE ROUND 463 (research round 1342, MEASUREMENT only): --eqfn-plain-top -- with --qf-pad2, ALSO register the PLAIN EQFN residual's theta
// mode nt-2 = 7 test (the registered lhs, every radial test, as the retained modes 0..nt-3), for a Jacobian / residual dump of R_7 (REVIEW_M48
// answer 4's seven-test projection is built from these offline).  --dump-eqfn-groups FILE -- after the evaluation, write the nodal values of
// EQFN's source groups (the generated defs: principal lap2 D0354, gradient squares D0359, psi-alpha cross D0366, lapse D0376, strain D0380,
// twist D0353, EQFN = D0383) and the registered lhs LHSQ per domain.  Default off: nothing registered, nothing written.
static bool g_eqfn_plain_top = false;
static std::string g_eqfn_groups_out;
// CODE ROUND 463 (research round 1345 (1), TRIAL): --qf-seven-test -- the SEVEN-TEST q PROJECTION (REVIEW_M48 answer 4, M50).  With --qf-pad2,
// the PLAIN EQFN mode-7 test is registered as well (as --eqfn-plain-top) and, in the least-squares step (app_lsq), per (domain, radial test m)
// the seven retained EQFN tests R_k (k = 0..6) are replaced by  2 R_0 - R_7  and  R_j - R_7 (j = 1..6)  -- Jacobian rows and residual alike,
// BEFORE production's row-max equilibration -- and the plain mode-7 rows themselves are zeroed (least-squares set, weight 0): row-neutral,
// 539 for 539 at 0.42 r43; the 78 QP7 pins kept.  R_k = the registered lhs' Kadath COS_EVEN coefficient k of the 9-node interpolant (aliased,
// round 1342 item 1).  Rows located from the row metadata: per domain the two EQFN Eq_inside equations, the window 0..6 first (mode-major,
// local row = k nr' + m), the plain top second (local row = m).  STAGEB_LSQ_SEVEN_DUMP=FILE (premise check): the recombined, equilibrated rows
// written at the first least-squares step, and NO step taken.  Default off: nothing registered, nothing recombined.
static bool g_qf_seven = false;
static struct { std::vector<int> tgt, src7, top; std::vector<double> ck; bool built = false; } g_seven;
static void seven_build(Kadath::System_of_eqs& syst, int m, int rank);
static void seven_apply(double* F)                     // one residual vector or Jacobian column (length m), in place
{
    for (size_t i = 0; i < g_seven.tgt.size(); i++) F[g_seven.tgt[i]] = g_seven.ck[i] * F[g_seven.tgt[i]] - F[g_seven.src7[i]];
    for (int r : g_seven.top) F[r] = 0.0;
}
// ROUND 429 (research round 901, task 2): --stageB-lsq-soft-orth LIST -- SOFT truncation holds: the truncation-orthogonality rows
// "SBO #k" with k in LIST (comma-separated indices / ranges a-b) move from dgglse's IMPOSED set into its LEAST-SQUARES set, with the same
// row-max W as every least-squares row; the others stay imposed.  Default empty: nothing changes.
static std::vector<char> g_lsq_soft_orth;
static bool lsq_soft_orth_row(const std::string& lb)
{
    if (g_lsq_soft_orth.empty() || lb.rfind("SBO #", 0) != 0) return false;
    const int k = std::atoi(lb.c_str() + 5);
    return k >= 0 && k < static_cast<int>(g_lsq_soft_orth.size()) && g_lsq_soft_orth[k];
}
static void (*g_sb_timer_print)(const void*, int) = nullptr;
static bool lsq_sbt_row(const std::string& lb)
{
    if (g_lsq_grades < 0 || lb.rfind("SBT ", 0) != 0) return false;
    const size_t p = lb.find(" g", 4);
    return p != std::string::npos && std::atoi(lb.c_str() + p + 2) >= g_lsq_grades;
}
static double g_lsq_rm = 0.0;              // r_m (the stage-B export's RM)
#ifdef TRUMPET_LSQ_LM
// ⚠ CODE ROUND 461 (research round 975, task (a)): --stageB-lsq-lm MU0 -- LEVENBERG-MARQUARDT damping of the LEAST-SQUARES part only: the
// least-squares set is augmented with sqrt(mu) I rows on the unknowns in dgglse's scaled space (z = X / Cs; right-hand side 0), the imposed
// rows exact as before; mu adapted per iterate (accepted at a 1: mu / 3; a < 1 or rejected: mu x 4; clamped to [1e-16, 1e-2]).  The fixed
// points are Gauss-Newton's (X = 0 there); the damping only changes the path.  Its own binary (finiteJ_probe_bulk2_v2_ng8_ts_lm).
static double g_lsq_lm_mu = -1.0;          // < 0: off
static double g_lsq_lm_min = 1e-16;        // --stageB-lsq-lm-min MUMIN: the adaptation's floor (round 461: the drift resumes when mu falls back)
static double g_lsq_lm_max = 1e-2;         // code round 463 (research round 1089): --stageB-lsq-lm-max MUMAX, the adaptation's ceiling (1e-2 as before)
#endif
// code round 463 (research round 1089, M4): --stageB-lsq-wfix -- the row weights W FIXED for the solve (one continuation step): taken from its
// first assembled Jacobian and kept at every later step, so ||W F|| is one norm across the steps (row max recomputed per Jacobian moved some
// rows' W x50 between steps at 0.40).  Default off: W from each Jacobian, as before.
static bool g_lsq_wfix = false;
// code round 463 M4d (research round 1040): the throat's COLLECTIVE evaluation points -- g_sb_pre (the values at the current unknowns, every
// rank: rank 0 runs the native forward and broadcasts) before each residual of the least-squares step, g_sb_prejac (the Jacobian, its columns
// split across the ranks) before Kadath's column loop; the evaluator's lazy calls then read the caches.  Empty without TRUMPET_STAGEB_MELLIN.
static std::function<void()> g_sb_pre, g_sb_prejac;
// code round 463 (research round 1077): the ALPHA-SCAN of the first least-squares step (env TRUMPET_LSQ_ASCAN="a1,a2,..."): before the line
// search, ||W F|| at the state - a X and at the state + a X for every a, against the linear model F0 - a A X (A the step's own Jacobian);
// the deviation D(a) = F(-a X) - F0 + a A X, total / matching / imposed, and its symmetric (curvature) and antisymmetric (Jacobian error
// along X) parts: S(a) = (F(-aX) + F(+aX))/2 - F0, E(a) = (F(+aX) - F(-aX))/(2a) - A X [D = S - a E]; per row group (the equation's label,
// first token) the largest.  Then the state is restored and the run STOPS (a diagnostic).
static std::vector<char> g_lsq_ism;
// code round 463 (research round 1088, the tangent error): --stageB-lsq-fd-cols NAMES (comma-separated numeric unknowns, SB###): those columns
// of every assembled Jacobian replaced by central differences of the forward (abs. step --stageB-lsq-fdh, default 1e-6);
// --stageB-lsq-echeck THR: before the line search, E = (F(+aX) - F(-aX)) / (2a) - A X at a = --stageB-lsq-echeck-a (1e-2); if ||W E|| > THR ||W A X||
// the --stageB-lsq-echeck-ncols (12) numeric columns carrying the step (|X_c| ||W A e_c||) are replaced by central differences and the step
// re-solved (once); --stageB-lsq-ls-min AMIN: the line search halves down to AMIN (the last trial AMIN itself; default 0.125, as before)
static std::vector<std::string> g_lsq_fd_names;
static double g_lsq_fdh = 1e-6, g_lsq_echeck = -1.0, g_lsq_echeck_a = 1e-2, g_lsq_ls_min = 0.125;
static int g_lsq_echeck_ncols = 12;
struct VarDoublePeek : Kadath::System_of_eqs {
    static const std::vector<std::string>& names(const Kadath::System_of_eqs& s) { return s.*(&VarDoublePeek::names_var_double); }
};
static void seven_build(Kadath::System_of_eqs& syst, int m, int rank)        // research round 1345 (1): locate the rows once (every rank)
{
    if (g_seven.built) return;
    std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
    syst.classify_equation_row_metadata(rmeta);
    const auto& EL = EqListPeek::eqs(syst);
    std::map<int, std::map<int, std::vector<std::pair<int, int>>>> by;       // domain -> EQFN equation index -> (local row, row)
    for (const auto& rw : rmeta) {
        if (rw.equation_type != "Eq_inside" || rw.eq_index < 0 || rw.eq_index >= static_cast<int>(EL.size()) || rw.row < 0 || rw.row >= m) continue;
        const std::string& en = std::get<0>(EL[rw.eq_index]);
        if (en.find("EQFN") == std::string::npos || en.rfind("multsint(multsint(", 0) == 0) continue;
        by[std::get<1>(EL[rw.eq_index])][rw.eq_index].push_back({rw.eq_local_row, rw.row});
    }
    for (auto& [d, eqs] : by) {
        if (eqs.size() != 2)
            throw std::runtime_error("--qf-seven-test: domain " + std::to_string(d) + ": " + std::to_string(eqs.size()) + " EQFN equations, not 2");
        const auto& win = eqs.begin()->second;                                // registered first: the window 0..nt-3
        const auto& top = std::next(eqs.begin())->second;                     // then the plain mode nt-2
        const int nrr = static_cast<int>(top.size());
        if (static_cast<int>(win.size()) != 7 * nrr)
            throw std::runtime_error("--qf-seven-test: domain " + std::to_string(d) + ": window rows " + std::to_string(win.size()) + " != 7 x " + std::to_string(nrr));
        std::vector<int> wr(7 * nrr, -1), tr(nrr, -1);
        for (const auto& [loc, r] : win) if (loc >= 0 && loc < 7 * nrr) wr[loc] = r;
        for (const auto& [loc, r] : top) if (loc >= 0 && loc < nrr) tr[loc] = r;
        for (int k = 0; k < 7; k++)
            for (int q = 0; q < nrr; q++) {
                if (wr[k * nrr + q] < 0 || tr[q] < 0) throw std::runtime_error("--qf-seven-test: unmapped EQFN row");
                g_seven.tgt.push_back(wr[k * nrr + q]);
                g_seven.src7.push_back(tr[q]);
                g_seven.ck.push_back(k == 0 ? 2.0 : 1.0);
            }
        for (int r : tr) g_seven.top.push_back(r);
        if (rank == 0) std::cout << "#  --qf-seven-test: domain " << d << ": " << 7 * nrr << " retained EQFN tests -> 2 R0 - R7, Rj - R7 (" << nrr
                                 << " radial tests); " << nrr << " plain mode-7 rows zeroed (least squares, weight 0)\n";
    }
    g_seven.built = true;
}
// round 1365 (--qf-u2, STAGEB_QFU2_DUMP): the new system J_new = P J T, g_new = P g (+ the H_7 pins), written with labels; rank 0 only
static void qfu2_dump(const Kadath::System_of_eqs& syst, const std::vector<double>& A, const Kadath::Array<double>& sec, int m, int n, const char* path)
{
    const int dtop = syst.get_space().get_nbr_domains() - 1;
    const Kadath::Domain* d2 = syst.get_space().get_domain(dtop);
    const int nr = d2->get_nbr_coefs()(0);                               // radial slots in d2 (17)
    const int nh = nr - 2;                                               // H's coefficients per mode (15)
    // S: the coefficients of z^2 T_i = (x - 1)^2 T_i / 4, i = 0..nh-1, in T_0..T_{nr-1} (exact: dyadic rationals)
    auto mul_xm1 = [&](const std::vector<double>& c) {
        std::vector<double> o(nr, 0.0);
        for (int j = 0; j < nr; j++) {
            if (c[j] == 0.0) continue;
            if (j == 0) o[1] += c[0];
            else { if (j + 1 < nr) o[j + 1] += 0.5 * c[j]; else if (c[j] != 0.0) throw std::runtime_error("qfu2: truncation in S"); o[j - 1] += 0.5 * c[j]; }
            o[j] -= c[j];
        }
        return o;
    };
    std::vector<std::vector<double>> S(nh, std::vector<double>(nr, 0.0));
    for (int i = 0; i < nh; i++) {
        std::vector<double> t(nr, 0.0);
        t[i] = 1.0;
        t = mul_xm1(mul_xm1(t));
        for (int j = 0; j < nr; j++) S[i][j] = 0.25 * t[j];
    }
    // the columns: QF in d2 (basis_mode = i + k nr, k = 0..7)
    std::vector<Kadath::ColumnMetadata> cm;
    syst.classify_columns(cm);
    if (static_cast<int>(cm.size()) != n) throw std::runtime_error("qfu2: column metadata size");
    auto trim = [](std::string t) { while (!t.empty() && t.back() == ' ') t.pop_back(); return t; };
    std::vector<int> qcol(8 * nr, -1);
    int first_q = -1;
    for (int c = 0; c < n; c++)
        if (trim(cm[c].var_name) == "QF" && cm[c].domain == dtop) {
            const int bm = cm[c].basis_mode;
            if (bm < 0 || bm >= 8 * nr) throw std::runtime_error("qfu2: QF d2 basis mode out of range");
            qcol[bm] = c;
            if (first_q < 0) first_q = c;
        }
    for (int b = 0; b < 8 * nr; b++) if (qcol[b] < 0) throw std::runtime_error("qfu2: missing QF d2 column");
    std::vector<char> isq(n, 0);
    for (int b = 0; b < 8 * nr; b++) isq[qcol[b]] = 1;
    // new columns: old order, the QF d2 block replaced at its first position by H (k, i), k-major (or the identity under the sham)
    struct NC { int old; int k; int i; };
    std::vector<NC> nc;
    for (int c = 0; c < n; c++) {
        if (g_qf_u2_sham || !isq[c]) { nc.push_back({c, -1, -1}); continue; }
        if (c == first_q) for (int k = 0; k < 8; k++) for (int i = 0; i < nh; i++) nc.push_back({-1, k, i});
    }
    // the rows: deletions
    std::vector<Kadath::System_of_eqs::RowMetadata> rm;
    syst.classify_equation_row_metadata(rm);
    const auto& EL = EqListPeek::eqs(syst);
    const auto& EI = EqListPeek::eqints(syst);
    std::vector<int> eqfn_cnt(EL.size(), 0);
    for (const auto& rw : rm)
        if (rw.equation_type == "Eq_inside" && rw.eq_index >= 0 && rw.dom == dtop && std::get<0>(EL[rw.eq_index]).find("EQFN") != std::string::npos)
            eqfn_cnt[rw.eq_index]++;
    std::vector<int> why(m, 0);                                          // 1 tail, 2 EQFN index 14, 3 QP7 d2
    std::vector<std::string> lab(m);
    for (const auto& rw : rm) {
        if (rw.row < 0 || rw.row >= m) continue;
        std::string nm = rw.equation_type == "Eq_int" ? std::get<0>(EI[rw.eq_index]) : std::get<0>(EL[rw.eq_index]);
        lab[rw.row] = rw.equation_type + " d" + std::to_string(rw.dom) + " local " + std::to_string(rw.eq_local_row) + " | " + nm;
        if (g_qf_u2_sham) continue;
        if (rw.equation_type == "Eq_bc" && rw.dom == dtop && nm.find("multr(QF)") != std::string::npos) why[rw.row] = 1;
        if (rw.equation_type == "Eq_inside" && rw.dom == dtop && nm.find("EQFN") != std::string::npos) {
            const int cnt = eqfn_cnt[rw.eq_index];
            if (cnt % 7 != 0) throw std::runtime_error("qfu2: d2 EQFN rows not 7 modes x nr'");
            const int nrt = cnt / 7, k = rw.eq_local_row / nrt, mm = rw.eq_local_row % nrt;
            if (mm == nrt - 1 && k >= 1 && k <= 6) why[rw.row] = 2;
        }
        if (rw.equation_type == "Eq_int" && nm.rfind("QP7 " + std::to_string(dtop) + " ", 0) == 0) why[rw.row] = 3;
    }
    std::vector<int> keep;
    int ndel[4] = {0, 0, 0, 0};
    for (int r = 0; r < m; r++) { if (why[r]) ndel[why[r]]++; else keep.push_back(r); }
    // the state's H (least squares S^T h = c per mode; the state is in span(S) after conversion) and the d2 mode-8 pad
    const Kadath::Val_domain& vq = (*g_qf_scalar)(dtop);
    vq.coef();
    const Kadath::Array<double>& cf = vq.get_coef_ref();
    auto coefQ = [&](int i, int k) { Kadath::Index pc(d2->get_nbr_coefs()); pc.set(0) = i; pc.set(1) = k; return cf(pc); };
    std::vector<std::vector<double>> H(8, std::vector<double>(nh, 0.0));
    std::vector<double> fitres(8, 0.0);
    for (int k = 0; k < 8; k++) {
        std::vector<double> c(nr);
        for (int i = 0; i < nr; i++) c[i] = coefQ(i, k);
        // normal equations on a 15 x 15 SPD system of dyadic entries (small, well scaled); residual reported
        std::vector<double> M(nh * nh, 0.0), rhs(nh, 0.0);
        for (int a = 0; a < nh; a++) {
            for (int b = 0; b < nh; b++) for (int j = 0; j < nr; j++) M[a * nh + b] += S[a][j] * S[b][j];
            for (int j = 0; j < nr; j++) rhs[a] += S[a][j] * c[j];
        }
        for (int a = 0; a < nh; a++) {                                    // Gaussian elimination (SPD, no pivoting needed)
            for (int b = a + 1; b < nh; b++) {
                const double f = M[b * nh + a] / M[a * nh + a];
                for (int q = a; q < nh; q++) M[b * nh + q] -= f * M[a * nh + q];
                rhs[b] -= f * rhs[a];
            }
        }
        for (int a = nh - 1; a >= 0; a--) {
            double t = rhs[a];
            for (int q = a + 1; q < nh; q++) t -= M[a * nh + q] * H[k][q];
            H[k][a] = t / M[a * nh + a];
        }
        double r2 = 0, c2 = 0;
        for (int j = 0; j < nr; j++) { double v = -c[j]; for (int a = 0; a < nh; a++) v += S[a][j] * H[k][a]; r2 += v * v; c2 += c[j] * c[j]; }
        fitres[k] = std::sqrt(r2);
    }
    std::ofstream o(path);
    o << std::setprecision(17);
    o << "# round 1365 --qf-u2" << (g_qf_u2_sham ? " (SHAM: identity map, no row edits)" : "") << ": rows " << (static_cast<int>(keep.size()) + (g_qf_u2_sham ? 0 : 14))
      << " cols " << nc.size() << " (old " << m << " x " << n << "); deleted: tails " << ndel[1] << ", EQFN index-14 " << ndel[2] << ", QP7 d2 " << ndel[3]
      << "; added pins " << (g_qf_u2_sham ? 0 : 14) << "; d2 nr " << nr << "\n";
    o << "# C newcol oldcol(-1 = H) k i label | T oldcol newcol value | R newrow oldrow(-1 = pin) label | G newrow value | J newrow newcol value | X oldrow reason label | H k i value | F k fitres | P8 i value\n";
    for (size_t j = 0; j < nc.size(); j++) {
        if (nc[j].old >= 0) o << "C " << j << " " << nc[j].old << " -1 -1 " << trim(cm[nc[j].old].var_name) << " d" << cm[nc[j].old].domain << " bm " << cm[nc[j].old].basis_mode << "\n";
        else {
            o << "C " << j << " -1 " << nc[j].k << " " << nc[j].i << " H d" << dtop << " k " << nc[j].k << " i " << nc[j].i << "\n";
            for (int mm = 0; mm < nr; mm++) if (S[nc[j].i][mm] != 0.0) o << "T " << qcol[mm + nc[j].k * nr] << " " << j << " " << S[nc[j].i][mm] << "\n";
        }
    }
    for (int r = 0; r < m; r++) if (why[r]) o << "X " << r << " " << (why[r] == 1 ? "tail" : why[r] == 2 ? "EQFN14" : "QP7d2") << " " << lab[r] << "\n";
    auto Aat = [&](int r, int c) { return A[static_cast<size_t>(c) * m + r]; };
    int nrow = 0;
    for (int r : keep) {
        o << "R " << nrow << " " << r << " " << lab[r] << "\n";
        o << "G " << nrow << " " << sec(r) << "\n";
        for (size_t j = 0; j < nc.size(); j++) {
            double v = 0;
            if (nc[j].old >= 0) v = Aat(r, nc[j].old);
            else for (int mm = 0; mm < nr; mm++) v += Aat(r, qcol[mm + nc[j].k * nr]) * S[nc[j].i][mm];
            if (v != 0.0) o << "J " << nrow << " " << j << " " << v << "\n";
        }
        nrow++;
    }
    if (!g_qf_u2_sham)
        for (int i = 0; i < 14; i++) {
            o << "R " << nrow << " -1 Eq_int d" << dtop << " local 0 | QH7 " << dtop << " " << i << "\n";
            o << "G " << nrow << " " << H[7][i] << "\n";
            for (size_t j = 0; j < nc.size(); j++) if (nc[j].old < 0 && nc[j].k == 7 && nc[j].i == i) o << "J " << nrow << " " << j << " 1\n";
            nrow++;
        }
    for (int k = 0; k < 8; k++) { for (int i = 0; i < nh; i++) o << "H " << k << " " << i << " " << H[k][i] << "\n"; o << "F " << k << " " << fitres[k] << "\n"; }
    for (int i = 0; i < nr; i++) o << "P8 " << i << " " << coefQ(i, 8) << "\n";
    std::cout << "#  --qf-u2" << (g_qf_u2_sham ? " (sham)" : "") << ": new system " << nrow << " x " << nc.size() << " written to " << path
              << " (deleted tails " << ndel[1] << ", EQFN index-14 " << ndel[2] << ", QP7 d2 " << ndel[3] << "); NO step (stage 2)\n";
}

static bool app_lsq(Kadath::System_of_eqs& syst, double prec, double& err, int it, int rank)
{
    if (g_sb_pre) g_sb_pre();
#ifdef TRUMPET_STAGEB_TSPLIT
    struct TsplitOn { TsplitOn() { sbe::tsplit_flag() = true; } ~TsplitOn() { sbe::tsplit_flag() = false; } } tsplit_on;   // round 419
#endif
    int nproc = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    Kadath::Array<double> sec(syst.sec_member());
    const int n = syst.get_nbr_unknowns(), m = sec.get_size(0);
    if (g_qf_seven) { seven_build(syst, m, rank); seven_apply(sec.set_data()); }   // research round 1345 (1)
    auto secm = [&]() {                                         // the residual as this step's rows (recombined under --qf-seven-test)
        Kadath::Array<double> F_(syst.sec_member());
        if (g_qf_seven) seven_apply(F_.set_data());
        return F_;
    };
    err = 0.0;
    for (int r = 0; r < m; r++) err = std::max(err, std::fabs(sec(r)));
    if (rank == 0) std::cout << "#  lsq step " << it << ": max|resid| before " << std::setprecision(10) << err << "  (" << m << " rows x "
                             << n << " unknowns)\n";
    if (err < prec) return true;
    static int floor_run = 0;                                   // round 419: consecutive floor steps
    static std::vector<double> A_keep;                          // round 420: the last assembled Jacobian (rank 0), --stageB-lsq-jac-reuse
    const bool reuse = g_lsq_jac_reuse && floor_run >= 1 && (rank != 0 || !A_keep.empty());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> mine;
    if (!reuse && g_sb_prejac) g_sb_prejac();
    if (!reuse) {
    syst.reset_do_col_J_cache();
    for (int c = rank; c < n; c += nproc) {
        Kadath::Array<double> col(syst.do_col_J(c));
        for (int r = 0; r < m; r++) mine.push_back(col(r));
    }
    }
    std::vector<double> A;                                           // column-major m x n, rank 0
    if (reuse) {
        if (rank == 0) { A = A_keep; std::cout << "#  lsq step " << it << ": --stageB-lsq-jac-reuse: the previous Jacobian reused (chord step at the floor)\n"; }
    } else if (rank == 0) {
        A.assign(static_cast<size_t>(n) * m, 0.0);
        for (int p = 0; p < nproc; p++) {
            std::vector<double> buf;
            const int cnt = p < n ? (n - p + nproc - 1) / nproc : 0;
            if (p == 0) buf.swap(mine);
            else {
                buf.resize(static_cast<size_t>(cnt) * m);
                if (cnt) MPI_Recv(buf.data(), cnt * m, MPI_DOUBLE, p, 402, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            for (int a = 0; a < cnt; a++)
                std::memcpy(&A[static_cast<size_t>(p + a * nproc) * m], &buf[static_cast<size_t>(a) * m], sizeof(double) * m);
        }
    } else if (!mine.empty()) {
        MPI_Send(mine.data(), static_cast<int>(mine.size()), MPI_DOUBLE, 0, 402, MPI_COMM_WORLD);
    }
    if (g_lsq_jac_reuse && rank == 0 && !reuse) A_keep = A;
    const double tasm = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // research round 1088: numeric columns by central differences of the forward (collective; rank 0's A updated)
    auto fd_column = [&](int c, double h) {
        auto mvc = [&](double d) {                                  // var -= d e_c
            Kadath::Array<double> Y(n);
            Y = 0.0;
            Y.set(c) = d;
            int conte = 0;
            syst.get_space().xx_to_vars_variable_domains(&syst, Y, conte);
            syst.xx_to_vars_delta(Y, conte);
        };
        auto Fnow = [&](std::vector<double>& Fv) {
            if (g_sb_pre) g_sb_pre();
            const Kadath::Array<double> Fk(syst.sec_member());
            Fv.resize(m);
            for (int r = 0; r < m; r++) Fv[r] = Fk(r);
        };
        std::vector<double> Fp, Fm;
        mvc(-h); Fnow(Fp);
        mvc(2 * h); Fnow(Fm);
        mvc(-h);
        if (rank == 0) for (int r = 0; r < m; r++) A[static_cast<size_t>(c) * m + r] = (Fp[r] - Fm[r]) / (2 * h);
    };
    const int nvd = syst.get_nvar_double();
    if (!g_lsq_fd_names.empty() && !reuse) {
        const auto& vn = VarDoublePeek::names(syst);
        std::string done_;
        for (const auto& nm : g_lsq_fd_names) {
            int c = -1;
            for (int q = 0; q < static_cast<int>(vn.size()); q++) {   // (Kadath normalises names: a trailing space)
                std::string t_ = vn[q];
                while (!t_.empty() && t_.back() == ' ') t_.pop_back();
                if (t_ == nm) c = q;
            }
            if (c < 0 || c >= nvd) throw std::runtime_error("--stageB-lsq-fd-cols: no numeric unknown " + nm);
            fd_column(c, g_lsq_fdh);
            done_ += " " + nm;
        }
        if (g_sb_pre) g_sb_pre();
        if (rank == 0) std::cout << "#  lsq step " << it << ": columns by central differences (h " << g_lsq_fdh << "):" << done_ << "\n";
    }
    if (g_qf_seven && rank == 0)                                    // research round 1345 (1): the seven-test rows, every column
        for (int c = 0; c < n; c++) seven_apply(&A[static_cast<size_t>(c) * m]);
    if (g_qf_u2 && std::getenv("STAGEB_QFU2_DUMP")) {                // round 1365 (stage 2): the new system written; NO step
        if (rank == 0) qfu2_dump(syst, A, sec, m, n, std::getenv("STAGEB_QFU2_DUMP"));
        MPI_Barrier(MPI_COMM_WORLD);
        return true;
    }
    Kadath::Array<double> X(n);
    std::vector<double> R0(m, 1.0);
    double phi0 = 0;
    int fail = 0;
    for (int ep_ = 0;; ep_++) {
    phi0 = 0;
    fail = 0;
    if (rank == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        auto Aat = [&](int r, int c) -> double { return A[static_cast<size_t>(c) * m + r]; };
        auto pow2 = [](double s) { int e; std::frexp(s, &e); return std::ldexp(1.0, e - 1); };
        // the matching rows
        std::vector<char> ism(m, 0);
        std::vector<double> sfw(m, 0.0);           // round 403: the scale-free weight of a matching row
        {
            std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
            syst.classify_equation_row_metadata(rmeta);
            const auto& EI = EqListPeek::eqints(syst);
            for (const auto& rw : rmeta)
                if (rw.equation_type == "Eq_int" && rw.eq_index >= 0 && rw.eq_index < static_cast<int>(EI.size()) && rw.row >= 0 &&
                    rw.row < m && ((std::get<0>(EI[rw.eq_index]).rfind("SBM", 0) == 0 &&
                    !(g_lsq_impose_qb && std::get<0>(EI[rw.eq_index]).rfind("SBM QB ", 0) == 0)) || lsq_sbt_row(std::get<0>(EI[rw.eq_index])) ||
                    lsq_soft_orth_row(std::get<0>(EI[rw.eq_index])) ||
                    (g_eq_axis_row && std::get<0>(EI[rw.eq_index]).rfind("AXQ ", 0) == 0) ||
                    (g_qf_endF && std::get<0>(EI[rw.eq_index]).rfind("QFE ", 0) == 0))) {   // research round 1342: remedy (c)
                    ism[rw.row] = 1;
                    const std::string& lb = std::get<0>(EI[rw.eq_index]);
                    if (g_lsq_wd1 != 1.0 && lb.rfind("SBM ", 0) == 0 && lb.find(" d1 ") != std::string::npos) ism[rw.row] = 2;
#if defined(TRUMPET_STAGEB_LIN) || defined(TRUMPET_STAGEB_MELLIN)
                    // code round 463 part 22 (research round 1008, N3b): the linear throat's TIKHONOV rows ("SBT TIK g<k> ...", in the least-
                    // squares set through --stageB-lsq-grades) keep W = 1: their weight is the file's (sqrt(w) p / s), not row-max equilibrated
                    if (lb.rfind("SBT TIK ", 0) == 0) ism[rw.row] = 4;
#endif
                    if (g_lsq_wmode == 1 && lb.rfind("SBT ", 0) != 0) {
                        if (lb.rfind("SBM ", 0) != 0) throw std::runtime_error("--stageB-lsq-w scalefree: combination rows (" + lb + ") not supported");
                        sfw[rw.row] = lb.find(" d1 ") != std::string::npos ? g_lsq_rm : 1.0;
                    }
                }
        }
        if (g_eq_axis_swap) {                      // round 440: E_q's plain theta-mode-0 rows dropped (least-squares set, weight 0)
            std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
            syst.classify_equation_row_metadata(rmeta);
            const auto& EL = EqListPeek::eqs(syst);
            int ndrop = 0;
            for (const auto& rw : rmeta) {
                if (rw.equation_type == "Eq_int" || rw.eq_index < 0 || rw.eq_index >= static_cast<int>(EL.size()) || rw.row < 0 || rw.row >= m) continue;
                const std::string& en = std::get<0>(EL[rw.eq_index]);
                if (en.find("EQFN") == std::string::npos) continue;
                const int d = std::get<1>(EL[rw.eq_index]);
                const int nrr = syst.get_space().get_domain(d)->get_nbr_coefs()(0) - 2;
                if (rw.eq_local_row < nrr) { ism[rw.row] = 3; ndrop++; }
            }
            if (it == 0) std::cout << "#  lsq: --eq-axis-swap: " << ndrop << " E_q theta-mode-0 rows dropped (least-squares set, weight 0); the AXS rows imposed\n";
        }
        if (g_qf_seven) for (int r : g_seven.top) ism[r] = 5;        // research round 1345 (1): the zeroed plain mode-7 rows, least squares
        std::vector<int> im, ic;
        for (int r = 0; r < m; r++) (ism[r] ? im : ic).push_back(r);
        g_lsq_ism.assign(ism.begin(), ism.end());                       // (research round 1077: the alpha-scan's row classes)
        const int mm = static_cast<int>(im.size()), p = static_cast<int>(ic.size());
        if (g_lsq_grades >= 0 && it == 0) std::cout << "#  lsq: --stageB-lsq-grades " << g_lsq_grades << ": throat rows of grade >= " << g_lsq_grades << " in the least-squares set\n";
        if (!g_lsq_soft_orth.empty() && it == 0) {
            int ns = 0;
            for (char c : g_lsq_soft_orth) ns += c ? 1 : 0;
            std::cout << "#  lsq: --stageB-lsq-soft-orth: " << ns << " truncation-orthogonality rows (SBO) listed for the least-squares set\n";
        }
        if (g_lsq_impose_qb && it == 0) std::cout << "#  lsq: --stageB-lsq-impose-qb: the SBM QB rows imposed; " << mm << " least-squares rows, " << p << " imposed\n";
        std::fill(R0.begin(), R0.end(), 0.0);
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) R0[r] = std::max(R0[r], std::fabs(Aat(r, c)));
        for (int r = 0; r < m; r++) R0[r] = R0[r] > 0 ? 1.0 / R0[r] : 1.0;
        if (g_lsq_wmode == 1) {                                         // round 403: the scale-free W on the matching rows
            std::vector<double> rat;
            for (int r = 0; r < m; r++) if (ism[r]) rat.push_back(R0[r] / sfw[r]);
            std::nth_element(rat.begin(), rat.begin() + rat.size() / 2, rat.end());
            const double cf = rat[rat.size() / 2];
            for (int r = 0; r < m; r++) if (ism[r]) R0[r] = cf * sfw[r];
            if (it == 0) std::cout << "#  lsq: matching-row W scale-free [C0; r_m C1], r_m " << std::setprecision(12) << g_lsq_rm << ", common factor " << cf << "\n";
        }
        if (g_eq_axis_swap) for (int r = 0; r < m; r++) if (ism[r] == 3) R0[r] = 0.0;   // round 440: the dropped rows, weight 0
#if defined(TRUMPET_STAGEB_LIN) || defined(TRUMPET_STAGEB_MELLIN)
        {                                                              // code round 463 part 22: the Tikhonov rows unweighted (W = 1)
            int ntik = 0;
            for (int r = 0; r < m; r++) if (ism[r] == 4) { R0[r] = 1.0; ntik++; }
            if (ntik && it == 0) std::cout << "#  lsq: " << ntik << " linear-throat Tikhonov rows (SBT TIK) in the least-squares set, W = 1\n";
        }
#endif
        if (g_lsq_wd1 != 1.0) {                                        // round 423: the matching d1 keys' weight x F
            int nd1 = 0;
            for (int r = 0; r < m; r++) if (ism[r] == 2) { R0[r] *= g_lsq_wd1; nd1++; }
            if (it == 0) std::cout << "#  lsq: --stageB-lsq-wd1 " << g_lsq_wd1 << ": " << nd1 << " matching d1 rows reweighted\n";
        }
        if (g_qf_seven) for (int r : g_seven.top) R0[r] = 0.0;        // research round 1345 (1): weight 0
        if (g_lsq_wfix) {                                              // research round 1089: W from the solve's first Jacobian
            static std::vector<double> R0_fix;
            if (R0_fix.size() != static_cast<size_t>(m)) {
                R0_fix = R0;
                std::cout << "#  lsq step " << it << ": --stageB-lsq-wfix: W fixed from this Jacobian for the solve\n";
            } else {
                double mx = 1.0, mn = 1.0;
                for (int r = 0; r < m; r++) if (R0_fix[r] > 0 && R0[r] > 0) { mx = std::max(mx, R0[r] / R0_fix[r]); mn = std::min(mn, R0[r] / R0_fix[r]); }
                std::cout << "#  lsq step " << it << ": --stageB-lsq-wfix: W kept (this Jacobian's own row max would differ x" << std::setprecision(3)
                          << mn << " .. x" << mx << ")\n";
                R0 = R0_fix;
            }
        }
        // code round 463 (research round 1109, K-X): STAGEB_LSQ_W_DUMP=FILE -- the least-squares rows' weights W as this step uses them, with
        // each row's max |A| over the numeric unknowns (columns < nvar_double: the linear throat's parameters) and over the field coefficients
        // (the bulk), and the numeric unknowns' names; one block per lsq step.  Default (unset): nothing written.
        if (rank == 0 && std::getenv("STAGEB_LSQ_W_DUMP")) {
            std::ofstream fw(std::getenv("STAGEB_LSQ_W_DUMP"), it == 0 ? std::ios::out : std::ios::app);
            const int nvd_ = syst.get_nvar_double();
            if (it == 0) {
                const auto& vn = VarDoublePeek::names(syst);
                fw << "NVD " << nvd_ << "\n";
                for (int q = 0; q < nvd_ && q < static_cast<int>(vn.size()); q++) fw << "VD " << q << " " << vn[q] << "\n";
            }
            std::vector<Kadath::System_of_eqs::RowMetadata> rmeta_;
            syst.classify_equation_row_metadata(rmeta_);
            const auto& EI_ = EqListPeek::eqints(syst);
            std::vector<std::string> lab_(m);
            for (const auto& rw : rmeta_)
                if (rw.equation_type == "Eq_int" && rw.eq_index >= 0 && rw.eq_index < static_cast<int>(EI_.size()) && rw.row >= 0 && rw.row < m)
                    lab_[rw.row] = std::get<0>(EI_[rw.eq_index]);
            fw << "STEP " << it << " " << m << " " << n << "\n";
            fw << std::setprecision(17);
            for (int r = 0; r < m; r++) {
                if (!ism[r]) continue;
                double mn_ = 0.0, mb_ = 0.0;
                int cn_ = -1, cb_ = -1;
                for (int c = 0; c < n; c++) {
                    const double v_ = std::fabs(Aat(r, c));
                    if (c < nvd_) { if (v_ > mn_) { mn_ = v_; cn_ = c; } }
                    else if (v_ > mb_) { mb_ = v_; cb_ = c; }
                }
                fw << "W " << r << " " << int(ism[r]) << " " << R0[r] << " " << mn_ << " " << cn_ << " " << mb_ << " " << cb_ << " " << lab_[r] << "\n";
            }
        }
        std::vector<double> Cs(n, 0.0);
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < m; r++) Cs[c] = std::max(Cs[c], std::fabs(R0[r] * Aat(r, c)));
            Cs[c] = Cs[c] > 0 ? 1.0 / pow2(Cs[c]) : 1.0;
        }
        double fm = 0, fc = 0, wm2 = 0;
        for (int r = 0; r < m; r++) { const double w = R0[r] * sec(r); phi0 += w * w; }
        for (int r : im) { fm = std::max(fm, std::fabs(sec(r))); wm2 += R0[r] * sec(r) * R0[r] * sec(r); }
        for (int r : ic) fc = std::max(fc, std::fabs(sec(r)));
        phi0 = std::sqrt(phi0);
        std::cout << "#  lsq step " << it << ": ||W F|| " << std::setprecision(6) << phi0 << ";  matching rows " << mm << " (max|F| "
                  << fm << ", ||W F||_m " << std::sqrt(wm2) << "), imposed rows " << p << " (max|F| " << fc << ")\n";
        bool seven_stop = false;
        if (g_qf_seven && std::getenv("STAGEB_LSQ_SEVEN_DUMP")) {     // research round 1345 (1): the premise check -- the recombined, equilibrated
            std::ofstream fs(std::getenv("STAGEB_LSQ_SEVEN_DUMP"));      // rows (W A and W F as dgglse receives them, before the column scaling)
            fs << std::setprecision(17) << "# seven-test rows: S row src7 ck W W*F ; J row col W*A ; T zeroed-row\n";
            for (size_t q = 0; q < g_seven.tgt.size(); q++) {
                const int r = g_seven.tgt[q];
                fs << "S " << r << " " << g_seven.src7[q] << " " << g_seven.ck[q] << " " << R0[r] << " " << R0[r] * sec(r) << "\n";
                for (int c = 0; c < n; c++) { const double v_ = Aat(r, c); if (v_ != 0.0) fs << "J " << r << " " << c << " " << R0[r] * v_ << "\n"; }
            }
            for (int r : g_seven.top) fs << "T " << r << "\n";
            std::cout << "#  lsq: --qf-seven-test: STAGEB_LSQ_SEVEN_DUMP written (" << g_seven.tgt.size() << " rows); NO step (premise check)\n";
            seven_stop = true;
        }
        if (seven_stop) {
            fail = 1;
        } else if (!(p <= n && n <= mm + p)) {
            std::cout << "#  lsq: dimensions p " << p << " <= n " << n << " <= mm + p " << mm + p << " violated\n";
            fail = 1;
        } else {
            std::vector<double> Aq(static_cast<size_t>(mm) * n), Bq(static_cast<size_t>(std::max(p, 1)) * n), cv(mm), dv(std::max(p, 1)), z(n);
            for (int c = 0; c < n; c++) {
                for (int a = 0; a < mm; a++) Aq[static_cast<size_t>(c) * mm + a] = R0[im[a]] * Aat(im[a], c) * Cs[c];
                for (int a = 0; a < p; a++) Bq[static_cast<size_t>(c) * p + a] = R0[ic[a]] * Aat(ic[a], c) * Cs[c];
            }
            for (int a = 0; a < mm; a++) cv[a] = R0[im[a]] * sec(im[a]);
            for (int a = 0; a < p; a++) dv[a] = R0[ic[a]] * sec(ic[a]);
            const std::vector<double> Aq0(Aq), Bq0(Bq), cv0(cv), dv0(dv);
            int info = 0, lw = -1;
            double wq = 0;
            const int ldb = std::max(p, 1);
            int ma = mm;                                                // the least-squares row count dgglse sees
#ifdef TRUMPET_LSQ_LM
            if (g_lsq_lm_mu > 0) {                                      // round 461: [W A_m Cs; sqrt(mu) I] z ~ [W F_m; 0]
                ma = mm + n;
                std::vector<double> Aa(static_cast<size_t>(ma) * n, 0.0), ca(ma, 0.0);
                const double sq = std::sqrt(g_lsq_lm_mu);
                for (int c = 0; c < n; c++) {
                    for (int a = 0; a < mm; a++) Aa[static_cast<size_t>(c) * ma + a] = Aq[static_cast<size_t>(c) * mm + a];
                    Aa[static_cast<size_t>(c) * ma + mm + c] = sq;
                }
                for (int a = 0; a < mm; a++) ca[a] = cv[a];
                Aq.swap(Aa);
                cv.swap(ca);
                std::cout << "#  lsq step " << it << ": --stageB-lsq-lm: mu " << std::setprecision(4) << g_lsq_lm_mu << "\n";
            }
#endif
            dgglse_(&ma, &n, &p, Aq.data(), &ma, Bq.data(), &ldb, cv.data(), dv.data(), z.data(), &wq, &lw, &info);
            lw = static_cast<int>(wq) + 1;
            std::vector<double> work(lw);
            dgglse_(&ma, &n, &p, Aq.data(), &ma, Bq.data(), &ldb, cv.data(), dv.data(), z.data(), work.data(), &lw, &info);
            if (info != 0) { std::cout << "#  lsq: dgglse info " << info << "\n"; fail = 1; }
            // the linear residuals, long double: imposed rows max |W (A X - F)|, matching ||W (A X - F)||_m
            double lc = 0, lm2 = 0, xn = 0;
            for (int a = 0; a < p; a++) {
                long double s = -static_cast<long double>(dv0[a]);
                for (int c = 0; c < n; c++) s += static_cast<long double>(Bq0[static_cast<size_t>(c) * p + a]) * z[c];
                lc = std::max(lc, std::fabs(static_cast<double>(s)));
            }
            for (int a = 0; a < mm; a++) {
                long double s = -static_cast<long double>(cv0[a]);
                for (int c = 0; c < n; c++) s += static_cast<long double>(Aq0[static_cast<size_t>(c) * mm + a]) * z[c];
                lm2 += static_cast<double>(s * s);
            }
            for (int c = 0; c < n; c++) { X.set(c) = Cs[c] * z[c]; xn += X(c) * X(c); }
            const double tsol = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            if (g_sb_timer_print && std::getenv("TRUMPET_TIMERS")) g_sb_timer_print(g_sbshared_timers, it);
            g_lsq_floor_ratio = wm2 > 0 ? std::sqrt(lm2) / std::sqrt(wm2) : 0.0;
            std::cout << "#  lsq step " << it << ": assembly " << tasm << " s, rank-0 dgglse " << tsol << " s;  linear: imposed rows max "
                      << "|W (A X - F)| " << std::setprecision(4) << lc << ", matching ||W (A X - F)||_m " << std::sqrt(lm2) << " (of "
                      << std::sqrt(wm2) << ");  |X| " << std::sqrt(xn) << "\n";
        }
    }
    MPI_Bcast(&fail, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (fail) throw std::runtime_error("--stageB-lsq: the least-squares step failed");
    MPI_Bcast(X.set_data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(R0.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    // research round 1091: no E-check on a FLOOR step (the least-squares step's own linear prediction cannot reduce the matching residual:
    // ||W (A X - F)||_m > 0.5 ||W F||_m) -- the step is noise-sized there and E / ||W A X|| is meaningless (0.40: 45.7 at ||W A X|| 2e-12)
    double fr_ = g_lsq_floor_ratio;
    MPI_Bcast(&fr_, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (g_lsq_echeck < 0 || ep_ > 0 || fr_ > 0.5) {
        if (rank == 0 && g_lsq_echeck >= 0 && ep_ == 0 && fr_ > 0.5)
            std::cout << "#  lsq step " << it << ": E-check skipped (a floor step: linear ratio " << std::setprecision(4) << fr_ << ")\n";
        break;
    }
    {                                                               // research round 1088: the Jacobian check along the step
        const double a = g_lsq_echeck_a;
        auto shiftX = [&](double d) {                               // var -= d X
            Kadath::Array<double> Y(n);
            for (int c = 0; c < n; c++) Y.set(c) = d * X(c);
            int conte = 0;
            syst.get_space().xx_to_vars_variable_domains(&syst, Y, conte);
            syst.xx_to_vars_delta(Y, conte);
        };
        auto Fnow = [&](std::vector<double>& Fv) {
            if (g_sb_pre) g_sb_pre();
            const Kadath::Array<double> Fk(secm());
            Fv.resize(m);
            for (int r = 0; r < m; r++) Fv[r] = Fk(r);
        };
        std::vector<double> Fm, Fp;
        shiftX(a); Fnow(Fm);                                        // var - a X
        shiftX(-2 * a); Fnow(Fp);                                   // var + a X
        shiftX(a);
        if (g_sb_pre) g_sb_pre();
        double ratio = 0, en = 0, axn = 0;
        std::vector<int> pick(std::max(g_lsq_echeck_ncols, 1), -1);
        if (rank == 0) {
            std::vector<double> AX(m, 0.0);
            for (int c = 0; c < n; c++) { const double xc = X(c); const double* col = &A[static_cast<size_t>(c) * m]; for (int r = 0; r < m; r++) AX[r] += col[r] * xc; }
            for (int r = 0; r < m; r++) {
                const double E = (Fp[r] - Fm[r]) / (2 * a) - AX[r];
                en += (R0[r] * E) * (R0[r] * E);
                axn += (R0[r] * AX[r]) * (R0[r] * AX[r]);
            }
            en = std::sqrt(en); axn = std::sqrt(axn);
            ratio = axn > 0 ? en / axn : 0.0;
            std::vector<std::pair<double, int>> wt;
            for (int c = 0; c < nvd; c++) {
                double an = 0;
                for (int r = 0; r < m; r++) { const double w = R0[r] * A[static_cast<size_t>(c) * m + r]; an += w * w; }
                wt.push_back({-std::fabs(X(c)) * std::sqrt(an), c});
            }
            std::sort(wt.begin(), wt.end());
            for (int q = 0; q < static_cast<int>(pick.size()) && q < static_cast<int>(wt.size()); q++) pick[q] = wt[q].second;
            std::cout << "#  lsq step " << it << ": E-check a " << a << ": ||W E|| " << std::setprecision(4) << en << " / ||W A X|| " << axn
                      << " = " << ratio << (ratio > g_lsq_echeck ? " > " : " <= ") << g_lsq_echeck << "\n";
        }
        MPI_Bcast(&ratio, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (ratio <= g_lsq_echeck) break;
        MPI_Bcast(pick.data(), static_cast<int>(pick.size()), MPI_INT, 0, MPI_COMM_WORLD);
        const auto& vn = VarDoublePeek::names(syst);
        std::string done_;
        for (int c : pick) if (c >= 0) { fd_column(c, g_lsq_fdh); if (g_qf_seven && rank == 0) seven_apply(&A[static_cast<size_t>(c) * m]); done_ += " " + (c < static_cast<int>(vn.size()) ? vn[c] : std::to_string(c)); }
        if (g_sb_pre) g_sb_pre();
        if (rank == 0) std::cout << "#  lsq step " << it << ": E-check failed: columns carrying the step by central differences (h " << g_lsq_fdh
                                 << "):" << done_ << "; the step re-solved\n";
    }
    }
    if (g_lsq_floor_w > 0 || g_lsq_jac_reuse) {
        MPI_Bcast(&g_lsq_floor_ratio, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        floor_run = g_lsq_floor_ratio > 0.5 ? floor_run + 1 : 0;
        if (rank == 0) std::cout << "#  lsq step " << it << ": floor test ||W (A X - F)||_m / ||W F||_m " << std::setprecision(4)
                                 << g_lsq_floor_ratio << " -> consecutive floor steps " << floor_run << " of " << g_lsq_floor_w << "\n";
    }
    // line search on ||W F||
    auto apply = [&](double a) {
        if (a == 0.0) return;
        Kadath::Array<double> Y(n);
        for (int c = 0; c < n; c++) Y.set(c) = a * X(c);
        int conte = 0;
        syst.get_space().xx_to_vars_variable_domains(&syst, Y, conte);
        syst.xx_to_vars_delta(Y, conte);
    };
    auto phi = [&]() {
        if (g_sb_pre) g_sb_pre();
        const Kadath::Array<double> F(secm());
        double s = 0;
        for (int r = 0; r < m; r++) s += (R0[r] * F(r)) * (R0[r] * F(r));
        s = std::sqrt(s);
        MPI_Bcast(&s, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        return s;
    };
    if (std::getenv("TRUMPET_LSQ_ASCAN") && it == 0) {
        std::vector<double> as;
        {
            std::stringstream ss(std::getenv("TRUMPET_LSQ_ASCAN"));
            std::string t;
            while (std::getline(ss, t, ',')) if (!t.empty()) as.push_back(std::stod(t));
        }
        if (const char* pt = std::getenv("TRUMPET_LSQ_ASCAN_PART")) {   // 'throat' (the numeric unknowns: X's first nvar_double entries) or
            const int nd = syst.get_nvar_double();                       // 'bulk' (the rest): X restricted to that part, so E splits by columns
            const bool th = std::string(pt) == "throat";
            for (int c = 0; c < n; c++) if ((c < nd) != th) X.set(c) = 0.0;
            if (rank == 0) std::cout << "#  ALPHA-SCAN: X restricted to the " << (th ? "throat (numeric unknowns 0.." : "bulk (columns ") << (th ? nd - 1 : nd) << (th ? ")" : "..)") << "\n";
        }
        std::vector<double> AX, F0(m);
        std::vector<std::string> grp(m, "?");
        if (rank == 0) {
            AX.assign(m, 0.0);
            for (int c = 0; c < n; c++) { const double xc = X(c); const double* col = &A[static_cast<size_t>(c) * m]; for (int r = 0; r < m; r++) AX[r] += col[r] * xc; }
            for (int r = 0; r < m; r++) F0[r] = sec(r);
            std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
            syst.classify_equation_row_metadata(rmeta);
            const auto& EI = EqListPeek::eqints(syst);
            const auto& EL = EqListPeek::eqs(syst);
            for (const auto& rw : rmeta) {
                if (rw.row < 0 || rw.row >= m || rw.eq_index < 0) continue;
                std::string nm;
                if (rw.equation_type == "Eq_int") { if (rw.eq_index < static_cast<int>(EI.size())) nm = std::get<0>(EI[rw.eq_index]); }
                else if (rw.eq_index < static_cast<int>(EL.size())) nm = std::get<0>(EL[rw.eq_index]) + "@d" + std::to_string(rw.dom);
                std::string g = nm.substr(0, nm.find(' '));
                if (g == "SBM" || g == "SBT") { std::stringstream q(nm); std::string a1, a2; q >> a1 >> a2; g = a1 + " " + a2; }
                grp[rw.row] = g;
            }
            std::cout << "#  ALPHA-SCAN (research round 1077): ||W F0|| " << std::setprecision(6) << phi0 << ";  |X| " << [&]{ double x = 0; for (int c = 0; c < n; c++) x += X(c) * X(c); return std::sqrt(x); }()
                      << ";  ||W A X|| " << [&]{ double x = 0; for (int r = 0; r < m; r++) x += (R0[r] * AX[r]) * (R0[r] * AX[r]); return std::sqrt(x); }() << "\n";
            std::cout << "#  ALPHA-SCAN columns: a | ||W F(-aX)|| (the step's side) model ||W(F0 - a AX)|| | ||W D|| matching imposed | ||W D||/a ||W D||/a^2 | "
                         "||W S||/a^2 ||W E|| (E the Jacobian error along X, per unit a) | ||W F(+aX)||\n";
        }
        double cur_s = 0.0;
        auto applyX = [&](double a) {                               // the state at var - a X (apply's sign), from var - cur_s X
            if (a == cur_s) return;
            Kadath::Array<double> Y(n);
            for (int c = 0; c < n; c++) Y.set(c) = (a - cur_s) * X(c);
            int conte = 0;
            syst.get_space().xx_to_vars_variable_domains(&syst, Y, conte);
            syst.xx_to_vars_delta(Y, conte);
            cur_s = a;
        };
        auto Fat = [&](double a, std::vector<double>& F) {
            applyX(a);
            if (g_sb_pre) g_sb_pre();
            const Kadath::Array<double> Fk(secm());
            F.resize(m);
            for (int r = 0; r < m; r++) F[r] = Fk(r);
        };
        for (double a : as) {
            std::vector<double> Fm, Fp;
            Fat(a, Fm);                                             // the step's side: var - a X
            Fat(-a, Fp);
            if (rank == 0) {
                double fm = 0, fp = 0, mo = 0, d2 = 0, dm = 0, dc = 0, s2 = 0, e2 = 0;
                std::map<std::string, std::array<double, 3>> G;    // per group: ||W D||^2, ||W S||^2, ||W E||^2
                for (int r = 0; r < m; r++) {
                    const double w = R0[r];
                    const double D = Fm[r] - F0[r] + a * AX[r];
                    const double S = 0.5 * (Fm[r] + Fp[r]) - F0[r];
                    const double E = (Fp[r] - Fm[r]) / (2 * a) - AX[r];         // F(+aX) - F(-aX) ~ 2a J X
                    fm += w * Fm[r] * w * Fm[r]; fp += w * Fp[r] * w * Fp[r];
                    mo += w * (F0[r] - a * AX[r]) * w * (F0[r] - a * AX[r]);
                    d2 += w * D * w * D; (g_lsq_ism.size() == static_cast<size_t>(m) && g_lsq_ism[r] ? dm : dc) += w * D * w * D;
                    s2 += w * S * w * S; e2 += w * E * w * E;
                    auto& g = G[grp[r]]; g[0] += w * D * w * D; g[1] += w * S * w * S; g[2] += w * E * w * E;
                }
                std::cout << "#  ALPHA-SCAN a " << std::setprecision(3) << a << " | " << std::setprecision(6) << std::sqrt(fm) << " " << std::sqrt(mo) << " | "
                          << std::sqrt(d2) << " " << std::sqrt(dm) << " " << std::sqrt(dc) << " | " << std::sqrt(d2) / a << " " << std::sqrt(d2) / (a * a)
                          << " | " << std::sqrt(s2) / (a * a) << " " << std::sqrt(e2) << " | " << std::sqrt(fp) << "\n";
                std::vector<std::pair<double, std::string>> gs;
                for (auto& kv : G) gs.push_back({kv.second[0], kv.first});
                std::sort(gs.rbegin(), gs.rend());
                std::cout << "#  ALPHA-SCAN a " << std::setprecision(3) << a << " groups (||W D||, ||W S||/a^2, ||W E||):";
                for (size_t q = 0; q < std::min<size_t>(8, gs.size()); q++) {
                    const auto& g = G[gs[q].second];
                    std::cout << "  [" << gs[q].second << "] " << std::setprecision(3) << std::sqrt(g[0]) << " " << std::sqrt(g[1]) / (a * a) << " " << std::sqrt(g[2]);
                }
                std::cout << "\n" << std::flush;
            }
        }
        applyX(0.0);
        // TRUMPET_LSQ_ASCAN_COLS="h1,h2" (with the scan): the numeric unknowns' columns (SB000.., Kadath's var_double, the first columns)
        // one at a time against central differences at the absolute steps h1, h2: ||W (FD_c - A e_c)|| / ||W A e_c||, and the row groups of
        // the largest error -- which of X's columns carry the Jacobian error E
        if (std::getenv("TRUMPET_LSQ_ASCAN_COLS")) {
            std::vector<double> hs;
            {
                std::stringstream ss(std::getenv("TRUMPET_LSQ_ASCAN_COLS"));
                std::string t;
                while (std::getline(ss, t, ',')) if (!t.empty()) hs.push_back(std::stod(t));
            }
            const int nd = syst.get_nvar_double();
            if (rank == 0) std::cout << "#  ASCAN-COLS: " << nd << " numeric unknowns (columns 0.." << nd - 1 << "); per column: |X_c|, ||W A e_c||, then per h: ||W E_c|| / ||W A e_c|| [largest group]\n";
            auto mv = [&](int c, double d) {
                Kadath::Array<double> Y(n);
                Y = 0.0;
                Y.set(c) = d;
                int conte = 0;
                syst.get_space().xx_to_vars_variable_domains(&syst, Y, conte);
                syst.xx_to_vars_delta(Y, conte);
            };
            auto Fnow = [&](std::vector<double>& F) {
                if (g_sb_pre) g_sb_pre();
                const Kadath::Array<double> Fk(secm());
                F.resize(m);
                for (int r = 0; r < m; r++) F[r] = Fk(r);
            };
            std::vector<int> cols;                                     // TRUMPET_LSQ_ASCAN_COLS_TOP=K: only the K columns carrying the step most
            {                                                          // (|X_c| ||W A e_c||), largest first; default all
                std::vector<std::pair<double, int>> wt;
                if (rank == 0)
                    for (int c = 0; c < nd; c++) {
                        double an = 0;
                        for (int r = 0; r < m; r++) { const double w = R0[r] * A[static_cast<size_t>(c) * m + r]; an += w * w; }
                        wt.push_back({-std::fabs(X(c)) * std::sqrt(an), c});
                    }
                std::sort(wt.begin(), wt.end());
                int K = std::getenv("TRUMPET_LSQ_ASCAN_COLS_TOP") ? std::atoi(std::getenv("TRUMPET_LSQ_ASCAN_COLS_TOP")) : nd;
                std::vector<int> cv(nd);
                if (rank == 0) for (int q = 0; q < nd; q++) cv[q] = wt[q].second;
                MPI_Bcast(cv.data(), nd, MPI_INT, 0, MPI_COMM_WORLD);
                cols.assign(cv.begin(), cv.begin() + std::min(K, nd));
            }
            for (int c : cols) {
                std::ostringstream line;
                double an = 0;
                if (rank == 0) {
                    for (int r = 0; r < m; r++) { const double w = R0[r] * A[static_cast<size_t>(c) * m + r]; an += w * w; }
                    an = std::sqrt(an);
                    line << "#  ASCAN-COL " << c << " |X_c| " << std::setprecision(3) << std::fabs(X(c)) << " ||W A e_c|| " << an;
                }
                for (double h : hs) {
                    std::vector<double> Fp, Fm;
                    mv(c, -h); Fnow(Fp);                           // (xx_to_vars_delta subtracts: var + h)
                    mv(c, 2 * h); Fnow(Fm);                        // var - h
                    mv(c, -h);
                    if (rank == 0) {
                        double e2 = 0;
                        std::map<std::string, double> G;
                        for (int r = 0; r < m; r++) {
                            const double E = R0[r] * ((Fp[r] - Fm[r]) / (2 * h) - A[static_cast<size_t>(c) * m + r]);
                            e2 += E * E;
                            G[grp[r]] += E * E;
                        }
                        std::string gb; double gv = -1;
                        for (auto& kv : G) if (kv.second > gv) { gv = kv.second; gb = kv.first; }
                        line << " | h " << h << ": " << std::sqrt(e2) / std::max(an, 1e-300) << " [" << gb << " " << std::sqrt(gv) << "]";
                    }
                }
                if (rank == 0) std::cout << line.str() << "\n" << std::flush;
            }
        }
        if (g_sb_pre) g_sb_pre();
        if (rank == 0) std::cout << "#  ALPHA-SCAN: the state restored; the run stops (a diagnostic)\n" << std::flush;
        return true;
    }
    // research round 1094 (spec section 48): the residual BY ROW GROUP at the start and at each trial point (the x68 rise, light instrumentation;
    // TRUMPET_LSQ_TRIAL_GROUPS=0 off) -- ||W F|| per group (the equation's name: SBM / SBT and its sub-label, else the first word), the 6 largest
    const bool tg_on = !(std::getenv("TRUMPET_LSQ_TRIAL_GROUPS") && std::string(std::getenv("TRUMPET_LSQ_TRIAL_GROUPS")) == "0");
    std::vector<std::string> tgrp;
    if (tg_on && rank == 0) {
        tgrp.assign(m, "?");
        std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
        syst.classify_equation_row_metadata(rmeta);
        const auto& EI = EqListPeek::eqints(syst);
        const auto& EL = EqListPeek::eqs(syst);
        for (const auto& rw : rmeta) {
            if (rw.row < 0 || rw.row >= m || rw.eq_index < 0) continue;
            std::string nm;
            if (rw.equation_type == "Eq_int") { if (rw.eq_index < static_cast<int>(EI.size())) nm = std::get<0>(EI[rw.eq_index]); }
            else if (rw.eq_index < static_cast<int>(EL.size())) nm = std::get<0>(EL[rw.eq_index]) + "@d" + std::to_string(rw.dom);
            std::string g = nm.substr(0, nm.find(' '));
            if (g == "SBM" || g == "SBT") { std::stringstream q(nm); std::string a1, a2; q >> a1 >> a2; g = a1 + " " + a2; }
            tgrp[rw.row] = g;
        }
    }
    auto trial_groups = [&](const std::string& tag) {
        if (!tg_on || rank != 0) return;
        const Kadath::Array<double> F(secm());
        std::map<std::string, double> G;
        for (int r = 0; r < m; r++) G[tgrp[r]] += (R0[r] * F(r)) * (R0[r] * F(r));
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : G) v.emplace_back(std::sqrt(kv.second), kv.first);
        std::sort(v.rbegin(), v.rend());
        std::cout << "#  lsq step " << it << ": groups at " << tag << ":";
        for (size_t q = 0; q < v.size() && q < 6; q++) std::cout << " [" << v[q].second << " " << std::setprecision(3) << v[q].first << "]";
        std::cout << "\n" << std::flush;
    };
    trial_groups("the start");
    std::vector<double> al = {1.0};                                  // halving down to --stageB-lsq-ls-min (research round 1088: 0.01), the last
    while (al.back() / 2 > g_lsq_ls_min * (1 + 1e-12)) al.push_back(al.back() / 2);   // trial the minimum itself
    if (al.back() > g_lsq_ls_min * (1 + 1e-12)) al.push_back(g_lsq_ls_min);
    const int nal = static_cast<int>(al.size());
    double cur = 0.0;
    std::vector<double> ph(nal, 0.0);
    int acc = -1;
    for (int k = 0; k < nal; k++) {
        apply(al[k] - cur); cur = al[k];
        ph[k] = phi();
        trial_groups("a " + std::to_string(al[k]));
        double ok = (ph[k] < phi0) ? 1.0 : 0.0;
        MPI_Bcast(&ok, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (ok > 0.5) { acc = k; break; }
    }
    if (acc < 0) { apply(-cur); cur = 0.0; }                       // no decrease: the step is rejected (the floor)
#ifdef TRUMPET_LSQ_LM
    if (g_lsq_lm_mu > 0) {                                          // round 461: the damping's adaptation (every rank alike)
        g_lsq_lm_mu = (acc == 0) ? std::max(g_lsq_lm_mu / 3.0, g_lsq_lm_min) : std::min(g_lsq_lm_mu * 4.0, g_lsq_lm_max);
    }
#endif
    if (rank == 0) {
        std::cout << "#  lsq step " << it << ": line search ||W F||: " << std::setprecision(6) << phi0 << " ->";
        for (int k = 0; k < nal && (acc < 0 || k <= acc); k++) std::cout << " (a " << al[k] << ") " << ph[k];
        std::cout << ";  " << (acc >= 0 ? "accepted a " : "NO DECREASE, step rejected: a ") << cur << "\n";
    }
    if (g_lsq_floor_w > 0 && floor_run >= g_lsq_floor_w) {      // round 419: W consecutive steps at the floor -- stop (the window)
        if (rank == 0) std::cout << "#  lsq step " << it << ": --stageB-lsq-floor-stop: " << g_lsq_floor_w << " consecutive floor steps -- stop\n";
        return true;
    }
    return false;
}

// ⚠ ROUND 352 (research round 691): --probe-after KMIN PREFIX (with --lsolve; diagnostic).  After the Newton loop: rewind to
// the step state k* >= KMIN of smallest sigma_min (state_k* = state_N + sum_{i >= k*} X_i, applied as one delta), there
// the residual, the dense Jacobian, the row-equilibrated B = R0 A and its smallest singular triplet (sigma, u, v) as in
// app_newton; then READ (i): for s in S the state moved by + s v (one delta, -s v, then restored by + s v), the residual's
// component u.(R0 F(s)), |R0 F(s)|, max |F(s)|.  Rank 0 writes PREFIX.probe.txt (the table), PREFIX.probe.vec (n rows: R0,
// u, v, F(0)) and PREFIX.probe.J (the Jacobian, n x n doubles, column-major, binary).
static void apply_delta(Kadath::System_of_eqs& syst, const std::vector<double>& d)       // var -= d
{
    const int n = static_cast<int>(d.size());
    Kadath::Array<double> X(n);
    for (int i = 0; i < n; i++) X.set(i) = d[i];
    int conte = 0;
    syst.get_space().xx_to_vars_variable_domains(&syst, X, conte);
    syst.xx_to_vars_delta(X, conte);
}
static void app_probe(Kadath::System_of_eqs& syst, int kmin, const std::string& prefix, int rank)
{
    int nproc = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    const int N = static_cast<int>(g_lsolve_X.size());
    if (N == 0) throw std::runtime_error("--probe-after: no --lsolve steps recorded");
    const int n = static_cast<int>(g_lsolve_X[0].size());
    int ks = std::min(kmin, N - 1);
    if (rank == 0)
        for (int k = std::min(kmin, N - 1); k < N; k++) if (g_lsolve_sigma[k] < g_lsolve_sigma[ks]) ks = k;
    MPI_Bcast(&ks, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) std::cout << "#  probe: rewinding to state " << ks << std::endl;
    std::vector<double> back(n, 0.0);
    for (int k = ks; k < N; k++) for (int i = 0; i < n; i++) back[i] -= g_lsolve_X[k][i];
    apply_delta(syst, back);                                           // var += sum X_i: state k*
    const Kadath::Array<double> sec(syst.sec_member());
    if (rank == 0) std::cout << "#  probe: residual at k* evaluated" << std::endl;
    syst.reset_do_col_J_cache();
    std::vector<double> mine;
    for (int c = rank; c < n; c += nproc) {
        Kadath::Array<double> col(syst.do_col_J(c));
        for (int r = 0; r < n; r++) mine.push_back(col(r));
    }
    if (rank == 0) std::cout << "#  probe: columns assembled" << std::endl;
    std::vector<double> A, R0(n, 0.0), u(n), v(n), b(n);
    double sigma = 0;
    if (rank != 0 && !mine.empty())
        MPI_Send(mine.data(), static_cast<int>(mine.size()), MPI_DOUBLE, 0, 352, MPI_COMM_WORLD);
    if (rank == 0) {
        A.assign(static_cast<size_t>(n) * n, 0.0);
        for (int p = 0; p < nproc; p++) {
            std::vector<double> buf;
            const int cnt = p < n ? (n - p + nproc - 1) / nproc : 0;
            if (p == 0) buf.swap(mine);
            else {
                buf.resize(static_cast<size_t>(cnt) * n);
                if (cnt) MPI_Recv(buf.data(), cnt * n, MPI_DOUBLE, p, 352, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            for (int a = 0; a < cnt; a++)
                std::memcpy(&A[static_cast<size_t>(p + a * nproc) * n], &buf[static_cast<size_t>(a) * n], sizeof(double) * n);
        }
        for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) R0[r] = std::max(R0[r], std::fabs(A[static_cast<size_t>(c) * n + r]));
        for (int r = 0; r < n; r++) R0[r] = R0[r] > 0 ? 1.0 / R0[r] : 1.0;
        std::vector<double> B(static_cast<size_t>(n) * n);
        for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) B[static_cast<size_t>(c) * n + r] = R0[r] * A[static_cast<size_t>(c) * n + r];
        std::vector<int> pB(n);
        int info = 0;
        const int one = 1;
        dgetrf_(&n, &n, B.data(), &n, pB.data(), &info);
        std::vector<double> w(n);
        for (int i = 0; i < n; i++) v[i] = std::sin(1.0 + 0.37 * i);
        auto nrm = [](std::vector<double>& x) { double s = 0; for (double a : x) s += a * a; return std::sqrt(s); };
        double nv = nrm(v); for (double& x : v) x /= nv;
        for (int k = 0; k < 40; k++) {
            w = v;
            dgetrs_("T", &n, &one, B.data(), &n, pB.data(), w.data(), &n, &info);
            v = w;
            dgetrs_("N", &n, &one, B.data(), &n, pB.data(), v.data(), &n, &info);
            nv = nrm(v); for (double& x : v) x /= nv;
        }
        w = v;
        dgetrs_("T", &n, &one, B.data(), &n, pB.data(), w.data(), &n, &info);
        const double nw = nrm(w);
        sigma = 1.0 / nw;
        for (int i = 0; i < n; i++) { u[i] = w[i] / nw; b[i] = sec(i); }
        std::ofstream fj(prefix + ".probe.J", std::ios::binary);
        fj.write(reinterpret_cast<const char*>(A.data()), static_cast<std::streamsize>(A.size() * sizeof(double)));
        std::ofstream fv(prefix + ".probe.vec");
        fv << std::setprecision(17);
        for (int i = 0; i < n; i++) fv << R0[i] << " " << u[i] << " " << v[i] << " " << b[i] << "\n";
    }
    MPI_Bcast(v.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    std::ofstream fo;
    if (rank == 0) {
        fo.open(prefix + ".probe.txt");
        fo << std::setprecision(17);
        fo << "# probe: " << N << " steps recorded; sigma_min per step:";
        for (double x : g_lsolve_sigma) fo << " " << x;
        fo << "\n# state k* = " << ks << " (sigma there at its step " << g_lsolve_sigma[ks] << "); recomputed sigma_min(R0 A) "
           << sigma << "\n# s  u.(R0 F)  |R0 F|  max|F|\n";
    }
    const double S[] = {0.0, 0.01, -0.01, 0.03, -0.03, 0.1, -0.1, 0.3, -0.3, 0.0};
    for (double s : S) {
        std::vector<double> d(n);
        for (int i = 0; i < n; i++) d[i] = -s * v[i];
        if (s != 0.0) apply_delta(syst, d);                           // var += s v
        const Kadath::Array<double> F(syst.sec_member());
        if (rank == 0) {
            double fu = 0, fn = 0, fm = 0;
            for (int i = 0; i < n; i++) { const double x = R0[i] * F(i); fu += u[i] * x; fn += x * x; fm = std::max(fm, std::fabs(F(i))); }
            fo << s << " " << fu << " " << std::sqrt(fn) << " " << fm << "\n";
            std::cout << "#  probe s " << s << ": u.(R0 F) " << fu << ", |R0 F| " << std::sqrt(fn) << ", max|F| " << fm << "\n";
        }
        if (s != 0.0) { for (double& x : d) x = -x; apply_delta(syst, d); }
    }
}
#endif

#ifdef TRUMPET_BULK2
// ⚠ ROUND 357: whole-word replacement of the six field names (PS PH QF BR BT QB) by names[q] in a Kadath expression
static std::string pv2_subst(const std::string& ex, const char* const names[6])
{
    static const char* orig[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
    auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    std::string out;
    for (std::size_t i = 0; i < ex.size();) {
        bool hit = false;
        if (!(i > 0 && word(ex[i - 1])))
            for (int q = 0; q < 6 && !hit; q++)
                if (ex.compare(i, 2, orig[q]) == 0 && !(i + 2 < ex.size() && word(ex[i + 2]))) {
                    out += names[q];
                    i += 2;
                    hit = true;
                }
        if (!hit) out += ex[i++];
    }
    return out;
}
#endif
static void emit(const std::string& k, double v)
{
    std::cout << "RESULT " << k << " " << std::setprecision(17) << v << "\n";
}

int main(int argc, char** argv)
{
#ifdef TRUMPET_SEXP
    std::cout << "#  TRUMPET_SEXP: S = rho beta.grad chi by the product rule in E_sigma / E_q / E_Phi (round 385 probe)\n";
    std::cout << "RESULT FJP_sexp 1\n";
#endif
#ifdef TRUMPET_EQREG
    std::cout << "#  TRUMPET_EQREG: E_q's twist group in the regular form (round 393 probe)\n";
    emit("FJP_eqreg", 1);
#endif
#ifdef TRUMPET_C3
    std::cout << "#  TRUMPET_C3: the bulk rows carry the C3 twist terms (round 384, H2 prepared, not adopted)\n";
    std::cout << "RESULT FJP_c3 1\n";
#endif
#ifdef TRUMPET_Q_REGULAR
    // ⚠ Round 236's rule: a build that changes the assembled system says so.
    std::cout << "#  TRUMPET_Q_REGULAR: q = sin^2(theta) q~; the unknown QF is q~"
                 " (and every dumped QF column is q~, not q)\n";
    emit("FJP_q_regular", 1);
#endif
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (argc < 2) {
        if (rank == 0)
            std::cerr << "usage: finiteJ_probe <backbone.dat> [--ntheta N] "
                         "[--perturb X]\n";
        MPI_Finalize();
        return 2;
    }
    int ntheta = 5;
    double perturb = 0.0;
    bool monolithic = false;
    // --clean: register ONLY the emitted sub-defs and equations.  The smoke,
    // vocabulary and parser-length batteries above them are diagnostics, not
    // part of the object under test, and they put ~45 extra defs -- five of
    // them 100 to 120 operations deep, at a stack limit known not to be
    // reproducible -- into the same System_of_eqs before the acceptance test
    // reads it.  Holding them out is the first thing a bisection on
    // registration order has to do, or "order" and "what else is registered"
    // are varied together.
    bool clean = false;
    // --extra-def "NAME = TEXT", repeatable: registered AFTER everything else
    // and reported at the probe point.  A re-spelling of a sub-def that is
    // already wrong, registered at a different position in the same system,
    // separates "this text evaluates wrong" from "this text evaluates wrong
    // HERE" -- which is the question a bisection on registration order asks.
    std::vector<std::string> extra;
    // --maxdefs K: register only the first K sub-defs (and no equations).  If a
    // sub-def is right at K = its own index and wrong at K = 309, then a LATER
    // registration changed it, and bisecting K names the one that did.
    int maxdefs = -1;
    // --extra-early: register the extras BEFORE anything is read back, instead
    // of after.  The difference between the two isolates whether reading a
    // def's operands is what makes a later sum of them come out right.
    bool extra_early = false;
    // --touch: read every sub-def back on every domain immediately after
    // registering it.  Reading a def is supposed to be an observation; if it
    // changes what a LATER def computes from it, it is not.
    bool touch = false;
    // --read-before NAME, repeatable: read exactly these defs, on the probe
    // domain only, immediately before the --extra-early registrations.  Naming
    // the reads one at a time is how the trigger gets isolated.
    std::vector<std::string> readbefore;
    bool readall = false;
    // --break-contract: register the emission WITHOUT the reads the header
    // requires.  It exists so finiteJ_check() can be shown to catch the breach;
    // a control that has never been seen to fail is not a control.
    bool breakcontract = false;
    // --break-basis: register QB in the basis the emission was NOT analysed
    // under, so the declaration check can be seen to refuse.  --no-basis-check
    // then skips the refusal, which is the only way to read the residuals under
    // the wrong basis; the two together say both what the check does and what
    // the seed can see.
    bool breakbasis = false, nobasischeck = false;
    // --table-noise EPS: multiply the tabulated R and W by 1 + EPS*u, u a
    // deterministic pseudo-random number in [-1, 1].  The residual's response
    // to a perturbation of KNOWN size is the amplification factor, and the
    // floor is then predicted rather than attributed: A times the table's own
    // error, which a 50-digit recomputation puts at 1e-15.
    double tablenoise = 0.0;
    // --seed-perturb EPS --pfield NAME: add a perturbation of KNOWN sup-norm EPS
    // to one unknown (or to all six), in that field's own angular basis, and
    // report the residual it produces.  The ratio is the operator's gain in
    // that direction, and 1/gain turns a residual into a solution-error bound.
    //
    // ⚠ The profile is generic in BOTH directions -- r-dependent and
    // theta-dependent, several harmonics -- because round 103's constant
    // coefficients made every r-derivative vacuous and round 93's unphysical
    // field gave the opposite answer.  And it is built in the field's DECLARED
    // basis: a perturbation in the wrong one would re-create a mixed-basis sum
    // and measure round 111's defect instead of the conditioning.
    double seedperturb = 0.0;
    std::string pfield = "all";
    // --pmix "w1,..,w6": weight the six fields' perturbations independently.
    // Six single-field gains bound the operator's gain from ABOVE; a
    // combination can cancel and be much smaller, and a near-null direction
    // would void any residual-to-solution bound.  This samples combinations.
    std::string pmix;
    // --dump-grid FILE: write the collocation grid Kadath actually built, so
    // the manufactured generator never re-derives a collocation formula.  A
    // duplicated formula is a second place to be wrong, and this one would be
    // wrong silently.
    std::string gridout;
    std::string defsout;   // --dump-defs FILE
    // ⚠ ROUND 157: the six FIELD values, which --dump-defs does not carry (it
    // dumps sub-defs).  The log detector needs q itself, not an equation.
    std::string fieldsout;  // --dump-fields FILE
    // --dump-fields-post: the same dump, AFTER --newton-delta has been applied.
    // ⚠ --dump-fields fires at its own site well before the delta is read, so
    // on a converged chain it writes the SEED and not the state.  The throat's
    // intrinsic geometry (round 252) has to be read off the converged fields,
    // so the dump is repeated at the one place where PS..QB carry the state:
    // immediately after xx_to_vars_delta.
    std::string fieldspost;  // --dump-fields-post FILE
    // --dump-eqvals FILE: every equation residual at every collocation point,
    // so the readout can be a PER-MODE NORM instead of a max.  ⚠ Research round
    // 521: round 212 read FJP_EQTW as a max and round 219 found std::max(x,NaN)
    // returns x, so a max can neither see a NaN nor distinguish "zero" from
    // "cancelling at the grid maximum".  The theta-mode decomposition is done
    // offline against the collocation angles written here.
    std::string eqvalsout;  // --dump-eqvals FILE
#ifdef TRUMPET_CHI_UNKNOWN
    // --chi-seed FILE: plant CH from a --dump-eqvals file's `D P48 ...` lines,
    // i.e. from D0048 evaluated ON A STATE by an earlier run.
    // ⚠ WHY A FILE AND NOT A RE-PLANT IN PLACE.  Round 263 re-planted CH from
    // D0048 after xx_to_vars_delta and it was a no-op; round 264 measured why.
    // The plant DOES reach the Scalar -- a direct Val_domain comparison gives
    // max|CH - D0048| = 0 exactly -- but ECHI still reads the old value, because
    // add_var makes the system hold its own Term_eq copy and neither
    // vars_to_terms() nor std_base() propagates a post-registration write into
    // the already-built def tree.  Seeding BEFORE add_var is the path the system
    // honours, and a file is how a state-dependent value gets there: run once to
    // dump D0048 on the state, run again with --chi-seed.
    std::string chiseed;    // --chi-seed FILE
#endif
    // --jac-balance: impose the BALANCE at every harmonic (research round 528).
    // The shooting reads `E_Phi/Ph + 2 E_sigma` at ell = 0 only; its ell >= 2
    // harmonics are Gate 1, which round 127's state satisfies to 1e-10 and
    // this one violates by +2.3.  The emitted row is division-free,
    //     TBAL = E_Phi(n-3) - Ph * E_q(-2),
    // and it is imposed as `TBAL - SPH * SBAL = 0` with SBAL ONE new scalar
    // unknown: TBAL is Ph times the balance, so `TBAL = Ph * SBAL` is exactly
    // `balance = SBAL` pointwise, while `TBAL = const` would NOT be (Ph is
    // theta-dependent and multiplying by it mixes harmonics).  nt rows against
    // one new column is a NET nt-1 conditions -- the ell >= 2 harmonics -- and
    // SBAL comes back as the shooting residual, read out of the system
    // instead of evaluated offline.
    // --drop-tephi: free TEPHI's ell >= 2 content, keeping only its ell = 0.
    // ⚠ NOT BY REMOVING ROWS.  add_eq_bc projects onto all nt tau modes and
    // there is no way to ask it for one; but giving the ell >= 2 harmonics
    // their own free coefficients has the same effect and IS expressible:
    //     TEPHI - (WP01*MCE01 + ... + WP{nt-1}*MCE{nt-1}) = 0
    // still assembles nt rows, nt-1 of which now merely DEFINE the WP's, so
    // the only condition left on the state is the ell = 0 harmonic.  Rows are
    // unchanged and nt-1 columns are added, which takes the --jac-balance
    // system from over-by-(nt-1) to SQUARE.
    // Justified by round 234's attribution -- TEPHI carries 22x and 34x its
    // share of the excess left-null weight and the balance exactly 0x -- and
    // NOT by a rank, which is not a number at this conditioning.
    bool jacbalance = false;   // --jac-balance
    bool droptephi = false;    // --drop-tephi
    // --jac-axisres: the AXIS RESIDUE of E_sh^theta, as one scalar row
    // (research round 541).  module2_final.py closes its 8x8 ell = 2 solve
    // with the vanishing of the 1/theta pole of the theta-momentum constraint
    // at the axis; the global multiplies E_sh^theta by sin^2 theta (round
    // 514), which clears the pole, and a pole multiplied away is a condition
    // removed, not imposed.
    // ⚠ NO AXIS EVALUATION IS NEEDED, because the throat amplitudes are
    // explicit sums over the SCALAR unknowns G%02d / H%02d times pure angular
    // profiles (throatth_amp_defs).  A Laurent expansion of deep5's UNWEIGHTED
    // E_sh^theta(n-2) about theta = 0 -- theta^-3 and theta^-2 vanish
    // identically, so the pole is exactly simple -- gives
    //     Res = -2 Bh'(0) - n bh(0) [ b1(0) + 6 u1(0) ]
    // and each axis datum is a plain sum of scalars: x(0) = sum_j X_j for the
    // COS_EVEN/COS_ODD families, Bh'(0) = sum_j 2(j+1) G_BT_j for SIN_EVEN.
    // Multiplied through by PS's axis value to clear the one division, the
    // row is the division-free
    //     TRES = -(sum G_PS) [ 4 sum_j (j+1) G_BT_j + n sum H_BR ]
    //            - 3 n (sum G_BR)(sum H_PS)  =  0
    // ONE condition, theta-independent: the residue is a number, not a
    // harmonic, so unlike --jac-balance there is no new unknown and no mode
    // count.  Rows +1, columns +0.
    // ⚠ Validated before it was built, three ways: b1 + 6 u1 == 0 identically
    // in n on round 176/224's closed forms (so the J = 0 backbone satisfies it
    // exactly, not to a tolerance); the five pole-column coefficients match
    // module2_final.py's independent 60-dps numerical extraction exactly,
    // including the irrational sqrt2/3 on c2s; and the combination vanishes on
    // module2's own regular-branch solution.
    bool jacaxisres = false;   // --jac-axisres
    // --grade1-replace: THE ell >= 2 GRADE-1 REPLACEMENT (research rounds
    // 543/575, code rounds 248/250).  Per ell >= 2 mode the six recursion
    // rows are rank 3 of 5 on the grade-1 unknowns, because E_Phi(-3) and
    // E_q(-n-2) are VACUOUS there; min-norm has been setting that two-per-mode
    // freedom to zero.  The fix is a REPLACEMENT, net row change zero:
    //     TEPHI, TEQFN      mode 0 only                      (1 + 1)
    //     TESHR2 = E_sh^r(2n-1), TESIG2 = E_sigma(n-2)
    //                       modes 1..nt-1                   (nt-1 + nt-1)
    // = 2nt, exactly what TEPHI and TEQFN supply at every mode now, so the
    // count stays 6nt - 3.  ⚠ add_eq_bc cannot take a subset of modes, so
    // every one of these goes through add_eq_mode, one coefficient per call
    // (Ope_mode reads the boundary value's cos(2k theta) coefficient k, the
    // same coefficient add_eq_bc's tau projection imposes for a COS_EVEN row).
    // Those are Eq_int rows and land AFTER the field equations in the row
    // order; the count check below is what says the system is still square.
    bool g1replace = false;    // --grade1-replace
    // --balance-l2 (research round 584): THE BALANCE RE-IMPOSED AT ell >= 2, in
    // place of TEPHI's modes 1..nt-1, which are vacuous at linear order.  It is
    // --jac-balance's registration (TBAL - Ph*SBAL at all nt COS_EVEN modes,
    // SBAL one trailing scalar unknown, so the ell = 0 balance comes back as
    // SBAL: READ, not imposed) with TEPHI cut to mode 0 by add_eq_mode.
    //     rows  +nt (TBAL) - (nt-1) (TEPHI's ell >= 2)  = +1
    //     cols  +1  (SBAL)                                     -> SQUARE
    // Round 555 demoted the ell >= 2 balance to a read because imposing it on
    // the floor-contaminated, axis-irregular states broke the outer loop; the
    // floor is fixed by --rhs-subtract and the axis by q = sin^2 q~, so this is
    // meant for finiteJ_probe_qreg and refuses --grade1-replace.
    bool balancel2 = false;    // --balance-l2
    double* sbal_ptr = nullptr;
    // --maximality (research rounds 590/594/596): THE THROAT'S GRADE-n
    // MAXIMALITY M(theta), the r^n coefficient of D_i beta^i on throat_th2's
    // ansatz, emitted by throat_emit.py --maximality from
    // analysis_na/maximality_gradeN.py as TMAX, with B_h = BTH = SBT (the G_BT
    // columns, beta^theta's LEADING amplitude) and u1, b1, q1 from H_PS, H_BR,
    // sin^2 HQF.  Imposed at modes 1..nt-1 by add_eq_mode IN PLACE OF TEQFN's
    // modes 1..nt-1 (identically zero at J = 0); TEQFN keeps mode 0.
    //     rows  -(nt-1) + (nt-1) = 0,  cols +0            -> still SQUARE
    // Only on the balanced q-regular binary: needs --balance-l2, refuses
    // --grade1-replace (which also rewrites TEQFN) and --jac-axisres.
    bool maximality = false;   // --maximality
    // --physical-h (research round 622; code round 294): THE SEED'S GRADE-1
    // NORMALISATION.  Round 176's closed forms take w0 = t.W0 = alpha(r_m),
    // i.e. they are written in rho = (r/r_m)^n; throat_th2, the emitted rows,
    // RECON and the NPS family (r^{g0+n}) are all rho = r^n.  So the seed's H
    // is the physical H times r_m^n (the backbone's own grade-1 coefficient is
    // 1610.5/1611.4/1612.6 x the seed's; 1/r_m^n = 1610.2), and G = F(r_m)/r_m^g0
    // carries the grade-1 term at r_m.  This flag seeds H x r_m^-n and moves
    // the grade-1 term out of G: G <- G - H r_m^n (scripts/rescale_h.py's
    // offline correction, done at the seed).  Seed only: rows, Jacobian and
    // RECON are untouched, and without the flag nothing changes.
    bool physh = false;        // --physical-h
    // --grade2-u2 (research rounds 622/623; code round 295): THE MINIMAL
    // GRADE-2 CLOSURE.  With physical H the rows TESIG, TBAL carry the grade-2
    // amplitude u2 of psi^2 at O(1) (and, through O(j^2), only u2 and H_BT).
    // u2 becomes a THROAT-ONLY unknown U2 = sum_k UUk ACEk (COS_EVEN, nt
    // modes; not a matching unknown), E_sigma(-2) with u2 is imposed at all nt
    // modes as TSIGU, and TESIG, TBAL gain their u2 parts DTSIG, DTBAL
    // (throat_emit.py --grade2-u2).  P2, q2, b2 truncated.
    //     rows +nt (TSIGU), cols +nt (UU)                      -> still SQUARE
    // Seeded at u2 = -5 W^2/24, W = G_PH/G_PS (the J = 0 closed form).  Needs
    // --physical-h, --balance-l2, --maximality; refuses --grade1-replace,
    // --jac-axisres, --drop-tephi, --jac-recursion-early.
    bool g2u2 = false;         // --grade2-u2
    // ⚠ AND A PLANTED LOGARITHM, so the detector can be shown to FIRE.  Round
    // 154 grouped three defects of one family -- checks whose failure mode was
    // unreachable -- and a detector that has never recovered a known signal is
    // the fourth.  --qlog C adds C log(r) to q, which is theta-independent and
    // so lands entirely in the m = 0 mode the detector fits.
    double qlog = 0.0;      // --qlog C
#ifdef TRUMPET_BULK2
    // ⚠ ROUND 335 (research round 664, step 2): the bulk changes, each OFF by default and announced when registered.
    bool eqfnsin2 = false;          // --eqfn-sin2: EQFN imposed as multsint(multsint(EQFN)) (sin^2-weighted tests)
    std::map<int, std::string> eqaxis_lhs;   // round 423: the registered EQFN lhs per domain (--eq-axis-row)
    bool eqfnhybrid = false;        // --eqfn-hybrid (round 406, research round 850, HYBRID_QROW_SPEC): implies --eqfn-plain; EQFN's tested
                                    // modes 0..nt-3 PLAIN (regular emission) and mode nt-2 sin^2-WEIGHTED (Eq_inside_window x 2)
    bool eqfnplain = false;         // --eqfn-plain (round 393, research rounds 810-811): EQFN registered UNWEIGHTED in theta (the regular
                                    // emission only, TRUMPET_EQREG): COS_EVEN rows e_0..e_{nt-2} of E_q itself, theta pad as --eqfn-sin2's
    std::string recomb;             // --recombine 786|787 (round 380 / research rounds 786-787): full-field rows E_q -> E_q + 4 E_sigma
                                    // (786) or E_q + 3 E_sigma + E_Phi/(2 Phibar) (787), and E_Phi -> E_Phi - 2 Phibar E_sigma (both)
    bool eqfndrop = false;          // --eqfn-sin2-droptop (round 337): the same tests with k = nt-1 dropped per radial index
    std::string amaxtable;          // --amax-table FILE: domain-0 rows x W<eq>(r) (no underscore: Kadath reads _ as an index) = 1 / (largest d_rr coefficient)
    bool komar = false;             // --komar: integ(KG) = 4 pi M (M = 1) on the domain-1/2 interface, mode 0
    double komar_m = 1.0;           // --komar-m M
    std::string horizontable;       // --horizon-table FILE (round 336): the horizon rows at r_H, from python_bulk --write-horizon
    bool thetapad = false;          // --theta-pad (round 341): the per-basis theta pad, COS_EVEN / SIN_EVEN / SIN_ODD 1, COS_ODD 2
    std::string stageA;             // --stageA FILE (round 342): the J = 0 throat closure (columns + C0 / C1), replacing the inherited throat
    std::string stageAdrop;         // --stageA-drop FILE (round 343): C1 matching rows dropped, "F k" per line (k the wavenumber)
    std::string stageB;             // --stageB FILE (round 345): the nonlinear throat closure (stageB_kadath.py export)
    int probekmin = -1; std::string probeout;   // --probe-after KMIN PREFIX (round 352, with --lsolve)
    std::string pv2coeffs, pv2dump;   // --pv2-coeffs FILE / --pv2-dump FILE (puncture v2, phase 2a, gate P0)
    std::string pv2expm1;           // --pv2-expm1-test FILE (round 357): the expm1 operator's gate, then exit
    bool pv2on = false;             // --pv2 (round 357): the puncture formulation's unknowns (remainders PU PF PB) and reconstructions
    std::string pv2dm;              // --pv2-dm FILE (round 357, needs --pv2 --stageB): the delta-M throat row (scripts/stageB_dm.py)
    std::string pv2p0b;             // --pv2-p0b FILE (round 357, gate P0b): the reconstructions against the seed's own fields
    std::string eqintout;           // --eqint-out FILE (round 357, gate P0b): every Eq_int row's value at the registered state
    std::string pv2eqs;             // --pv2-eqs FILE (round 358): the emitted remainder equations (scripts/pv2_emit.py)
    std::string pv2state;           // --pv2-state FILE (round 358, gate E0): the six unknowns set to polynomial states
    std::string pv2e0;              // --pv2-e0 FILE (round 358, gate E0): every emitted atom and equation at every node
    std::string pv2resid;           // --pv2-resid FILE (round 359, gates P1-P2): every row's residual with Kadath's row metadata
    std::string pv2sbdelta;         // --pv2-sbdelta FILE (round 359, gate P2): NU values added to the stage-B Kadath scalars' seeds
    std::string ffstate, ffe0;      // --ff-state FILE / --ff-e0 FILE (round 360, P2 read 1): the FULL-FIELD control -- node perturbations
                                    // of the six fields ("M F d i j f": F *= 1 + f; "N F d i j v": F += v; "S F d i j v": F = v, applied in file order) and the six rows
    std::string lsolve;             // --lsolve MODE (round 351): app-side Newton linear solve (plain / equil / refine / equil+refine)
    std::string stageBxform;        // --stageB-xform FILE (round 349, needs --stageB): the throat unknowns in matching-visible coordinates
    std::string stageBrows;         // --stageB-rows FILE (round 345): the throat rows to register (indices into the exported rows)
    std::string stageBmcomb;        // --stageB-mcomb FILE (round 399): the kept matching rows registered as COMBINATIONS (R3)
    bool stageBlsq = false;         // --stageB-lsq (round 402): EVERY matching key registered; Gauss-Newton (app_lsq) steps
    std::string applystep; double applyeps = 0.0;   // --apply-step FILE EPS (round 405, diagnostic): var -= EPS X before the Newton block
    std::string sbtestin, sbtestout; // --stageB-eval-test IN OUT (round 345): run the evaluator on states, write rows / Jacobians, exit
    std::string defstore, defapply;  // --defect-store FILE / --defect FILE (round 347): the J = 0 defect b0, stored / subtracted
    bool horizonlive = false;       // --horizon-live (round 347, needs --stageB): horizon rows rebuilt on the current state
    bool komarbphi = false;         // --komar-betaphi (round 347, needs --stageB --komar): Komar's K^r_phi beta^phi term
    double hzp1 = 0.0, hzp2 = 0.0;  // --hz-perturb E1 E2 (round 347, gate iv-b): BR *= 1 + E1 cos 2th, BT += E2 sin 2th
    std::string hzdump;             // --hz-dump FILE (round 347): the horizon rebuild's nodes, jets, A0 B0 C0, rows
    std::string fdkomar;            // --fd-komar FILE (round 348, gate h-c): the Komar row's Jacobian columns vs 4th-order FD
    std::string solveout;           // --solve-out PREFIX (round 348): per Newton step the residual (PREFIX.res<it>); at the end the
                                    // fields (PREFIX.fields, the --dump-fields format), stage-B unknowns (PREFIX.sb), x_H (PREFIX.hz)
    bool jacmpi = false;            // --jac-dump-mpi (round 346): the dumped Jacobian's columns assembled across MPI ranks
                                    // (do_newton's round-robin), gathered to rank 0, written in the serial format
#endif
    std::string jacdump;   // --dump-jacobian FILE (BULK rows only)
    // --dump-rowmeta FILE: Kadath's own per-row metadata (FILE.rows, FILE.cols,
    // dump_tagged_jacobian_metadata_csv) and the eq_index -> expression table
    // (FILE.eqs), so a row is attributed to an EQUATION by the library that
    // assembled it -- round 258's classifier failure was a map built outside.
    std::string rowmeta;
    // ⚠ STEP 1 OF THE BVP BUILD (round 134): the row/column counts must be
    // ATTRIBUTED to named fields and equations, not inferred from the total.
    // These two let a SUBSET be registered, so the per-field column count and
    // the per-equation row count are read off directly instead of divided out
    // of 528*ntheta - 176, which is not even divisible by six.
    std::string jacfields = "all";   // --jac-fields PS,PH,...
    std::string jaceqs = "all";      // --jac-eqs EQTW,ESHR,...
    // ⚠ STEP 2 OF THE BVP BUILD (round 135): interface matching rows ONLY, no
    // physics boundary row.  The system stays RECTANGULAR and nothing is
    // claimed; the point is to exercise the interface machinery against a count
    // known in advance -- 3 interfaces x 2 (value and derivative) x the field
    // angular modes 6*ntheta - 3 = 36*ntheta - 18.
    bool jacinterfaces = false;      // --jac-interfaces
    // ⚠ STEP 3 (round 136): the two outer rows, t_Q = 0 and 2 t_U + t_G = 0.
    // Prediction, stated before running: Phb and qf are both COS_EVEN, so
    // ntheta modes each and 2*ntheta rows.
    bool jacouter = false;           // --jac-outer
    // ⚠ STEP 4's INNER BLOCK (research round 397 ruling 3).  C0 and C1 at
    // r_match for six fields.  The prediction, stated before running, is
    // 12*ntheta - 6 rows -- two conditions per field per ANGULAR MODE, and the
    // mode counts are not ntheta for all six (BT is SIN_EVEN -> nt-2, QB is
    // COS_ODD -> nt-1), which is exactly the correction step 2 needed.
    // ⚠ THIS REGISTERS ROWS ONLY.  The matching's new unknowns -- the throat
    // system's free data -- are NOT registered, because their number is not
    // settled: round 398 measured the deficient row-subspace as SKEW to the
    // parity blocks, so the tower's two functions carry no angular basis to
    // count.  The deficit reported here is therefore the ROW count against the
    // bulk, not the inner block's net contribution, and it is labelled as such.
    bool jacinner = false;           // --jac-inner
    // ⚠ THE BRACKET EXPERIMENT (round 185).  Round 184 changed the BACKGROUND
    // while holding the matching structure fixed and the grading persisted.
    // This changes the STRUCTURE while holding the background fixed.
    //   full  C0 and C1 for six fields         12nt - 6   (the default)
    //   half  C0 only, six fields               6nt - 3   -- research's literal
    //         spec; ⚠ with no matching unknowns this makes the system SQUARE,
    //         so there is no kernel and nothing to grade.  Run anyway, because
    //         "there is nothing to measure" is itself the answer to that form.
    //   net   dr(F) = 0 for PS, PH, QF, BR only     4nt   -- the block that
    //         carries no unknown in the posed system, i.e. the inner block's
    //         NET contribution (round 172).  With no matching unknowns this
    //         reproduces the deficit 2nt - 3 EXACTLY by a different mechanism,
    //         which is the comparison that can actually be made.
    std::string jacinnermode = "full";   // --jac-inner-mode full|half|net|iso
    // six characters, one per field in the order PS PH QF BR BT QB:
    // E = even under the composite isometry -> dr(F) = 0 at the minimal
    // surface, O = odd -> F = 0.  The count is 6nt - 3 for all 64.
    std::string isoparity;               // --iso-parity EEEOOE
    // ⚠ STEP 4's MATCHING UNKNOWNS (research round 414 ruling 1).  The inner
    // rows above register ROWS ONLY, and round 171 measured the consequence:
    // with every specified row in, the assembly has FULL COLUMN RANK, so the
    // posed system's kernel cannot be reached from any dumpable matrix.  The
    // directions that are free live in COLUMNS this probe does not have.
    //
    // --jac-match registers them: 8nt - 6 Kadath scalar unknowns, the throat
    // system's free data, entering the C0/C1 rows they are specified to enter.
    //   grade-0  6nt - 3   one per field per angular mode, in that field's own
    //                      basis, subtracted from the C0 (value) row
    //   tower    2nt - 3   COS_ODD (nt-1) + SIN_EVEN (nt-2), subtracted from
    //                      the C1 (derivative) rows of QB and BT
    // ⚠ THE TOWER'S PLACEMENT IS THE ONE REPRESENTATIONAL CHOICE HERE, and it
    // is not free: round 164 measured the free subspace's column count as
    // 2nt - 3 by INTERSECTION with the parity blocks, and COS_ODD + SIN_EVEN is
    // the only class pair that reproduces it (the other nine admissible pairs
    // give 2nt - 2, 2nt - 1 or 2nt).  Coinciding counts is not the same as the
    // subspace BEING that pair, and that is stated rather than assumed.
    // ⚠ THE BASIS-ASSIGNMENT INSTRUMENT (research round 416 ruling 3).
    // --jac-match-break showed this build CANNOT answer which angular family
    // each matching amplitude belongs to: the plant is reinterpreted because a
    // sum takes its first operand's theta basis (round 111), so a single-mode
    // coefficient array stays single-mode whichever family it is read in.
    //
    // ⚠ SO THIS ROUTES THROUGH NO SUM AT ALL.  It plants a known combination of
    // a family's modes into THE FIELD ITSELF -- pointwise values, transformed
    // by the field's own declared base -- and reads the inner tau rows off the
    // RHS.  No Term_eq addition is involved anywhere, so the mistagging cannot
    // reach it.
    //
    // ⚠ AND THE READING IS A RATIO, NOT A VALUE, because the tau projection may
    // normalise each mode differently and a single plant cannot separate that
    // normalisation from the planted amplitude.  Two plants do: with a_k = 1
    // and a_k = k+1 over the same family, row j must satisfy
    //     rhs_j(B) / rhs_j(A) = j + 1
    // exactly, whatever c_j is.  That identifies WHICH angular mode each row
    // picks off, which is the question.
    //   A   a_k = 1     in each field's DECLARED family
    //   B   a_k = k+1   in each field's DECLARED family
    //   WA/WB  the same two, but BT is given COS_EVEN modes and QB SIN_EVEN
    //          ones -- the WRONG families.  The ratio must then FAIL to be
    //          j + 1, or the instrument is not measuring the family either.
    std::string basisprobe;          // --basis-probe A|B|WA|WB
    bool jacmatch = false;           // --jac-match
    // ⚠ ROUND 193, research round 485.  Round 483 found the series has no rank
    // deficiency -- it has two leading amplitudes its equations do not
    // determine, Bh and Qh -- and round 397's "deficiency 2 at every cut" was
    // that fact mis-read through p-indexing as a dependency.  The tower's
    // 2nt - 3 unknowns were registered against round 397's number, so they may
    // DOUBLE-COUNT a freedom already sitting in Bh and Qh among the leading six.
    // With this flag only the 6nt - 3 grade-0 amplitudes are registered, against
    // the same 12nt - 6 inner rows: 3051 + 27 = 3078 columns against 3078 rows
    // at nt = 5, square before any measurement.
    bool jacmatchnotower = false;    // --jac-match-notower
    bool seedmatch = false;          // --seed-match
    // ⚠ --jac-match-break WAS WRITTEN AS A NEGATIVE CONTROL AND CAME BACK
    // NEGATIVE, WHICH IS THE RESULT.  It gives BT's grade-0 amplitudes a
    // COS_EVEN profile where their row is SIN_EVEN, and the intent was that the
    // column stop being single-row.  It does not: round 172 compared the two
    // dumps column by column and the only difference is at 1e-16.
    //
    // The reason is round 111's: Kadath tags a sum with its FIRST operand's
    // theta basis, so `BT - G * MCE00` reinterprets the profile's COEFFICIENT
    // ARRAY in BT's basis, and a single-mode array stays a single-mode array
    // whichever family it is read in.  So the incidence check below tests
    // BIJECTIVITY and unit coupling -- both real and both necessary -- and it
    // is BLIND to the basis assignment.  Stated here rather than claimed
    // otherwise: this flag is kept because it is what measured that.
    //
    // ⚠ The consequence cuts both ways, and the useful direction is the second:
    // this build does NOT validate which angular family each matching amplitude
    // belongs to, AND the kernel measurement cannot be contaminated by getting
    // it wrong, because the assembled Jacobian is the same either way.
    bool jacmatchbreak = false;      // --jac-match-break
    bool jacrec = false;             // --jac-recursion
    bool jacrecearly = false;        // --jac-recursion-early
    double ampgen = 0.0;             // --amp-generic X
    // ⚠ THE OUTER BLOCK, VALUE AND DERIVATIVE, ALL SIX FIELDS (round 165).
    // Not a proposed BC set: a SPANNING SET of outer-boundary functionals, so
    // that dim(image of ker(bulk+interfaces) under restriction to the outer
    // boundary) can be measured.  That dimension is how much of the interior's
    // undetermined freedom is visible as far-field data, and it is the number
    // the outer specification must be written against -- research round 400
    // ruled that "one condition per field per angular mode" was an assumption.
    bool jacouterfull = false;       // --jac-outer-full
    // ⚠ ROUND 186: WHERE the spanning set is EVALUATED, not what it is.
    // Rounds 184-185 bracketed the 4 + (2nt-7) grading by changing the
    // BACKGROUND with the structure fixed and the STRUCTURE with the background
    // fixed; it survived both.  The item neither session had listed is the one
    // the grading is DEFINED AGAINST -- these functionals.  `-1` keeps the
    // historical behaviour (the outer face of dtop, which on the compact domain
    // is r = infinity); 0..dtop puts the SAME twelve blocks on the outer face of
    // an interior domain, i.e. at a FINITE radius, changing where they live
    // without changing what they are.
    int jacouterfulldom = -1;        // --jac-outer-full-dom <d>
    // ⚠ ROUND 155: the two outer rows registered SEPARATELY, because research
    // round 379 found that multr(QF) = 0 is not what it is named for.  It is
    // not t_Q = 0 (which needs no imposing) and not the asymptotic condition
    // (which must fix the ln r coefficient or the additive constant); it is
    // q = 0 at r = 3.9389, where q is small and not zero -- an approximation
    // imposed as a condition, which a COUNT cannot see.  --jac-outer-rows
    // selects a subset so the two can be told apart.
    std::string jacouterrows = "q,phb";   // --jac-outer-rows q,phb
    // ---- --newton: THE SOLVE (round 201) ---------------------------------
    // ⚠ The registration is EXACTLY --dump-jacobian's: the six fields as
    // variables, the matching amplitudes as variables, the same rows.  Newton
    // adds nothing to the system -- it solves the one that has been measured
    // for eight rounds -- which is why the flag shares the whole path and only
    // the file write is gated on --dump-jacobian.
    bool donewton = false;
    int  newtonmax = 8;
    double newtonprec = 1e-12;
    // --nexp: the throat exponent, hardcoded to sqrt(2) until now.  ⚠ THIS IS
    // NOT THE SHOOTING.  It makes n settable so its effect can be MEASURED;
    // the shooting needs a scalar residual whose zero defines n, and there is
    // none in the p_max = 1 system (see NOTES_finiteJ_bvp.md, round 201).
    double nexp = std::sqrt(2.0);
    std::string newtonfields;   // --newton-fields FILE
    // ---- the J = 0 diagnostic (round 202, research round 498) -------------
    // ⚠ TWO VARIANTS, AND THEY ARE DIFFERENT SYSTEMS.  The ruling says
    // "replace the two vacuous C0 rows on q and q-bar by Dirichlet on their
    // amplitudes", and separately that the two fields "carry effectively
    // NEUMANN ONLY at the inner face".  For g0 = 0 the pair is
    //     C0   F - sum_j G_j M_j = 0        (defines G; imposes nothing)
    //     C1   dr(F) - sum_j G_j dr(M_j) = 0  ->  dr(F) = 0, since dr(r^0) = 0
    // so replacing ONE of them by the amplitude row  sum_j G_j M_j = 0  gives:
    //     --inner-amp-pin  (C0 replaced)  ->  {G = 0, dr(F) = 0}  -- the field
    //         still has NEUMANN ONLY.  This is the ruling's literal text.
    //     --inner-amp-dir  (C1 replaced)  ->  {F(r_m) = 0, G = 0}  -- a genuine
    //         DIRICHLET on the field.  This is what the ruling's purpose needs.
    // Both are count-preserving and touch no columns.  Both are run, because
    // `pin` is the negative control that shows the closure is the Dirichlet and
    // not the pinning of an amplitude that was always free.
    std::string ampdir, amppin;   // --inner-amp-dir / --inner-amp-pin  QF,QB
    // ---- --newton-delta FILE: apply an EXTERNALLY COMPUTED Newton step ----
    // Round 203.  The minimum-norm step has to be computed where the singular
    // values can be compared across LAPACK drivers -- that is how the noise
    // floor is DERIVED rather than chosen -- and that is offline.  This is the
    // hook back in: xx_to_vars_delta is public and is exactly what do_newton
    // calls, so the iteration is
    //     probe --dump-jacobian  ->  offline truncated solve  ->  probe
    //     --newton-delta (accumulated)  --dump-jacobian  ->  ...
    // ⚠ SIGN: xx_to_vars_delta SUBTRACTS (system_of_eqs.cpp:557), so the file
    // carries X solving  J X = b,  not  J X = -b.
    // ⚠ ORDER: applied AFTER every add_var and after the equations are
    // registered, which is where do_newton applies it.  Anywhere earlier and
    // the unknown count it asserts against is not final.
    std::string newtondelta;
    // ---- --eq-prefactor NAME:k,... : multiply an equation by r^k BEFORE the
    // tau projection (round 205, research round 502 ruling 2).
    // ⚠ WHY THIS IS NOT A ROW SCALING.  A radial prefactor applied to the
    // assembled ROW is a diagonal multiplier, and round 205 measured the
    // minimum-norm step to be EXACTLY invariant under one (||dx|| identical to
    // seven digits under a 10^+-7 scaling).  Applied to the EXPRESSION, multr
    // mixes radial modes before the tau projection drops the top coefficient,
    // so it changes WHICH combination is discarded.  That is the only part of
    // the prefactor proposal that can reach this solver, and this flag isolates
    // it.
    // ⚠ INTEGER POWERS ONLY.  The leading grades are -2, -1, -2, -n-3, -2n-2,
    // -2; four are integers and two are not, so E_Phi and E_q cannot be treated
    // this way and are left alone.  A partial test is still a test: if the four
    // move nothing, the two will not either.
    std::string eqpref;
    // ---- --tail-readout: the 1/r coefficients at the r = infinity node ------
    // Round 207, research round 504 ruling (3).  On the compact domain multr
    // raises the decay order, so the VALUE of multr(F) at the r = infinity node
    // IS F's 1/r coefficient -- which is why the outer rows are written that
    // way.  Round 206 tried to get it by fitting r(PH-1) in powers of 1/r and
    // got 7e-4 to 1.1e-3 across fit degrees 2-4, against a floor of alpha =
    // 4.6e-4.  ⚠ A fit cannot resolve it; the coefficient is EXACT in Kadath and
    // is a readout, not a row.  With phv carrying Phibar's node value, multr(PH)
    // is free and this is the theorem-level check the draft describes.
    bool tailout = false;
    // ⚠ ROUND 156: the MIXED outer row  r d_r q + lambda q = 0, which
    // interpolates between the two limits research named.  For q ~ c log r + d
    // the Dirichlet limit (lambda -> infinity) fixes d and the Neumann limit
    // (lambda = 0) fixes c, and round 155 measured the second as nearly implied
    // by the bulk.  Sweeping lambda maps the whole family in one pass, so
    // "no member is well-conditioned" is a measurement rather than two points.
    bool jacmixed = false;
    double jacmixlam = 0.0;          // --jac-outer-mixed LAMBDA
    double outerpert = 0.0;          // --outer-perturb DELTA: add DELTA/r^p to PH
    int outerpow = 1;                // --outer-perturb-pow p
    // ⚠ ROUND 137: the constant gauge family, as MULTIPLICATIVE scalings.
    // CONVENTIONS l.16 absorbs a two-parameter constant family with
    // U(inf) = Q(inf) = F(inf) = 0.  psi^2 = (R/r)e^{2 eps U} and
    // alpha = W e^{eps F}, so a constant U shift scales PS and a constant F
    // shift scales alpha -- and Phb = alpha psi^2 carries both.  These two
    // apply the scalings directly so the family can be walked.
    double scalePS = 1.0, scalePH = 1.0, scaleBR = 1.0;  // --scale-ps/-ph/-br F
    // ⚠ ROUND 146: --esht-nt2 registers the weighted E_sh^theta through one
    // multsint, so its TAU PROJECTION drops from ntheta-1 to ntheta-2.
    // Research round 365's count: the weighted row is COS_ODD and carries
    // ntheta-1 angular modes, while BT -- the field it is paired with -- is
    // SIN_EVEN and carries ntheta-2.  The system imposes one more mode of
    // equation than the field has, once per radial slot, which is the 88.
    // multsint takes COS_ODD to SIN_EVEN (the measured operator/basis lattice),
    // so sin(theta) * E_sh^theta is the SAME equation away from the axis,
    // projected onto ntheta-2 modes, and it imposes nothing at theta = 0.
    // ⚠ It is NOT another weight: round 104 measured multsint . divsint = id at
    // 1.1e-16 and the operand here is a finished, pole-free row, so nothing
    // about the divsint contract changes.  What changes is the projection.
    // ⚠ ADOPTED, research round 366 ruling 2: this is ON, and --no-esht-nt2
    // turns it off for an A/B.  Absent means the ADOPTED value, never the
    // permissive one -- rounds 125, 143 and 144 each cost a round to a flag
    // whose absence meant False, and the convention is now the project's.
    bool eshtnt2 = true;             // --esht-nt2 / --no-esht-nt2
    // ⚠ STEP 4, FIRST PIECE (round 148): S_def, the deformed reference lapse's
    // contribution.  working_draft.tex l.1971-1973 defines
    //   alpha_P^{(n)} := alpha_P^{n/sqrt2},   delta := n/sqrt2 - 1
    // and l.1996-2003 gives
    //   S_def = delta [ Lap3 ln alpha_P + 2 D ln Phb_P . D ln alpha_P
    //                   + D ln(r sin th) . D ln alpha_P ]
    //           + delta^2 (D ln alpha_P)^2
    // l.2004-2006: it "carries no field and so enters the residual and never
    // the Jacobian: the Newton solve is unchanged and only the right-hand side
    // moves", which is why this piece is buildable and checkable with no solve.
    // --sdef DELTA runs it; the two self-checks the draft states are run with
    // it and are the whole point of doing this piece first.
    bool sdef = false;
    double sdefdelta = 0.0;          // --sdef DELTA
    // ⚠ --jj SETS THE SPIN CONSTANT WITHOUT MANUFACTURED DATA.  Until now JJ
    // came from the manufactured file or was 0, and round 126 lost a round to
    // add_cst("JJ", 0.0) while the data was at J = 0.1.  The J = 0 seed with
    // JJ != 0 is a legitimate and useful state: q = 0 there, so the E_q
    // residual IS the source, which is what the t_Q monopole question needs.
    double jjoverride = 0.0;
    bool havejj = false;             // --jj J
    // ⚠ --compact INCLUDES THE COMPACT DOMAIN, which nothing in this thread has
    // exercised (research round 368).  The probe has always stopped at the last
    // finite shell because the seed as WRITTEN is 0/0 there -- R/r and C r/R^3
    // with R = Rr*r and r = infinity.  But the table carries Rr and oor = 1/r
    // as columns, and in those the same seed is
    //     psi^2 = Rr,   Phb = W Rr,   beta~^r = C oor^2 / Rr^3
    // with no 0/0 anywhere: at r = infinity the table gives W = 1, Rr = 1,
    // oor = 0 exactly.  The finite-shell path is left BYTE-IDENTICAL -- it
    // still computes R/rr -- because rewriting it would move every number this
    // thread has published.
    bool compact = false;            // --compact
    // ⚠ ROUND 151: an explicit B-hat^theta / beta~^r profile, so the monopole
    // sweep can carry the note's OWN throat form as a named member instead of
    // scanning blind.  analysis/note/main.tex l.1967-1968:
    //   \hat\mB^\theta &= \alpha_0 \tb_0 r^{\sqrt{2}+1} A \sin\theta \cos\theta
    //   \mB^r          &= \alpha_0 \tb_0 r^{\sqrt{2}+1} ( A \sin^2\theta + B/\sqrt2 )
    // and l.1971: "where $A,B,C, D$ are constant to be determined."
    // ⚠ THE TWO SHARE A AND THE SAME RADIAL POWER, so a BT-only sweep is not
    // the throat solution.  --br-prof exists for exactly that reason and the
    // tied run is reported beside the untied one.
    double btpow = 0.0, btamp = 0.0;     // --bt-prof POW AMP : AMP r^POW sin cos
    int btang = 2;                       // --bt-ang M        : sin(M theta)/2
    // ⚠ --bt-taper: AMP r^POW / (1 + r^2)^POW instead of AMP r^POW.
    // The bare power VANISHES at the throat as required but GROWS without
    // bound outward, and this grid reaches r = 409.99 -- so --bt-prof 2 0.004
    // puts 336 at the outer end against fields of order 1.  Round 180 measured
    // the consequence: the outer-visibility gap collapsed from 1e3-1e4 to
    // O(1) at EVERY amplitude down to 0.004, which reads as "any beta^^theta
    // dissolves the four" and is in fact the profile blowing up where the
    // spectrum is measured.  The taper is ~r^POW inward and ~r^-POW outward,
    // so it vanishes at BOTH ends as a physical beta^^theta must.
    bool bttaper = false;                // --bt-taper
    double brpow = 0.0, bramp = 0.0, brB = 0.0;  // --br-prof POW A B
    // ⚠ ROUND 152: the note's THREE-FIELD throat configuration, applied with
    // its own coefficients rather than as a shape plus a free amplitude.
    // analysis/note/main.tex l.1966-1968:
    //   u            = u_0 + (1/(2 sqrt2)) alpha_0 r^sqrt2 ( A sin^2 th + D )
    //   Bhat^theta   = alpha_0 tb_0 r^{sqrt2+1} A sin th cos th
    //   B^r          = alpha_0 tb_0 r^{sqrt2+1} ( A sin^2 th + B/sqrt2 )
    // l.1969's varphi is NOT applied: it needs C and E, which research did not
    // carry across, and importing them from the earlier version's section is
    // exactly the substitution this project keeps paying for.
    // psi^2 = (R/r) e^{2u}, so the u perturbation enters as PS *= exp(2 du).
    bool throat = false;
    double thA = 0.0, thB = 0.0, thD = 0.0, tha0 = 0.0, thb0 = 0.0;
    // ⚠ ROUND 153: l.1969's varphi, with C and E PASSED IN rather than known.
    //   \vp = (1/sqrt2) alpha_0 Phb_0 r^{2 sqrt2 - 1} ( C sin^2 th + E )
    // Phibar = alpha psi^2 and varphi is its log perturbation, so this enters
    // as PH *= exp(dvp).  It exists so that the linear RESPONSE to C and to E
    // can be measured and the C that would close the A* gap can be SOLVED FOR
    // -- which is a statement about what C would have to be, not a value of C.
    double thC = 0.0, thE = 0.0, thP0 = 0.0;   // --phi-prof C E Phb_0
    // --manufactured FILE: fill the six unknowns from a table and compare the
    // equations against the sources tabulated beside them.  The FIELD SET and
    // the EQUATION NAMES are read from the file's header, so changing either
    // costs a re-run of the generator and no edit here.
    std::string manfile;
    for (int i = 2; i < argc; i++) {
        const std::string k = argv[i];
        if (k == "--ntheta") ntheta = std::stoi(argv[++i]);
        else if (k == "--perturb") perturb = std::stod(argv[++i]);
        else if (k == "--try-monolithic") monolithic = true;
        else if (k == "--clean") clean = true;
        else if (k == "--extra-def") extra.push_back(argv[++i]);
        else if (k == "--maxdefs") maxdefs = std::stoi(argv[++i]);
        else if (k == "--extra-early") extra_early = true;
        else if (k == "--touch") touch = true;
        else if (k == "--read-before") readbefore.push_back(argv[++i]);
        else if (k == "--read-all") readall = true;
        else if (k == "--break-contract") breakcontract = true;
        else if (k == "--break-basis") breakbasis = true;
        else if (k == "--no-basis-check") nobasischeck = true;
        else if (k == "--table-noise") tablenoise = std::stod(argv[++i]);
        else if (k == "--seed-perturb") seedperturb = std::stod(argv[++i]);
        else if (k == "--pfield") pfield = argv[++i];
        else if (k == "--pmix") pmix = argv[++i];
        else if (k == "--dump-grid") gridout = argv[++i];
        else if (k == "--dump-defs") defsout = argv[++i];
        else if (k == "--dump-fields") fieldsout = argv[++i];
        else if (k == "--dump-fields-post") fieldspost = argv[++i];
        else if (k == "--dump-eqvals") eqvalsout = argv[++i];
#ifdef TRUMPET_CHI_UNKNOWN
        else if (k == "--chi-seed") chiseed = argv[++i];
#endif
        else if (k == "--jac-balance") jacbalance = true;
        else if (k == "--balance-l2") { balancel2 = true; jacbalance = true; }
        else if (k == "--maximality") maximality = true;
        else if (k == "--physical-h") physh = true;
        else if (k == "--grade2-u2") g2u2 = true;
        else if (k == "--jac-axisres") jacaxisres = true;
        else if (k == "--grade1-replace") g1replace = true;
        else if (k == "--drop-tephi") droptephi = true;
        else if (k == "--qlog") qlog = std::stod(argv[++i]);
#ifdef TRUMPET_BULK2
        else if (k == "--eqfn-sin2") eqfnsin2 = true;
        else if (k == "--eqfn-plain") eqfnplain = true;
        else if (k == "--eqfn-hybrid") { eqfnplain = true; eqfnhybrid = true; }
        else if (k == "--eq-axis-row") g_eq_axis_row = true;
        else if (k == "--eq-axis-swap") g_eq_axis_swap = true;
        else if (k == "--qf-pad2") g_qf_pad2 = true;
        else if (k == "--qf-u2") g_qf_u2 = true;                      // round 1365 (stage 2), default off
        else if (k == "--regq") g_regq = true;                        // round 1377 (SOLVER_S10), default off
        else if (k == "--qf-u2-sham") { g_qf_u2 = true; g_qf_u2_sham = true; }
        else if (k == "--qf-endpoint-f") g_qf_endF = true;
        else if (k == "--eqfn-plain-top") g_eqfn_plain_top = true;      // research round 1342: measurement only
        else if (k == "--qf-seven-test") g_qf_seven = true;             // research round 1345 (1): the seven-test projection trial
        else if (k == "--dump-eqfn-groups") g_eqfn_groups_out = argv[++i]; // research round 1342: measurement only          // research round 1342: remedy (c) trial (see g_qf_endF)
        else if (k == "--stageB-lsq-wd1") g_lsq_wd1 = std::stod(argv[++i]);
        else if (k == "--stageB-lsq-soft-orth") {                       // round 429: "a-b,c,..." -> the SBO indices
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                const size_t d = tok.find('-');
                const int a = std::atoi(tok.substr(0, d).c_str()), b = d == std::string::npos ? a : std::atoi(tok.substr(d + 1).c_str());
                if (a < 0 || b < a) { std::cerr << "FATAL: --stageB-lsq-soft-orth: bad range " << tok << "\n"; return 1; }
                if (static_cast<int>(g_lsq_soft_orth.size()) <= b) g_lsq_soft_orth.resize(b + 1, 0);
                for (int q = a; q <= b; q++) g_lsq_soft_orth[q] = 1;
            }
        }
        else if (k == "--recombine") recomb = argv[++i];
        else if (k == "--eqfn-sin2-droptop") eqfndrop = true;
        else if (k == "--amax-table") amaxtable = argv[++i];
        else if (k == "--komar") komar = true;
        else if (k == "--komar-m") komar_m = std::stod(argv[++i]);
        else if (k == "--horizon-table") horizontable = argv[++i];
        else if (k == "--theta-pad") thetapad = true;
        else if (k == "--stageA") stageA = argv[++i];
        else if (k == "--stageA-drop") stageAdrop = argv[++i];
        else if (k == "--stageB") stageB = argv[++i];
        else if (k == "--stageB-rows") stageBrows = argv[++i];
        else if (k == "--stageB-mcomb") stageBmcomb = argv[++i];
        else if (k == "--stageB-lsq") stageBlsq = true;
        else if (k == "--stageB-lsq-impose-qb") g_lsq_impose_qb = true;
        else if (k == "--stageB-lsq-grades") g_lsq_grades = std::atoi(argv[++i]);
        else if (k == "--stageB-lsq-floor-stop") g_lsq_floor_w = std::atoi(argv[++i]);
        else if (k == "--stageB-lsq-fd-cols") { std::stringstream ss_(argv[++i]); std::string t_; while (std::getline(ss_, t_, ',')) if (!t_.empty()) g_lsq_fd_names.push_back(t_); }
        else if (k == "--stageB-lsq-fdh") g_lsq_fdh = std::atof(argv[++i]);
        else if (k == "--stageB-lsq-echeck") g_lsq_echeck = std::atof(argv[++i]);
        else if (k == "--stageB-lsq-echeck-a") g_lsq_echeck_a = std::atof(argv[++i]);
        else if (k == "--stageB-lsq-echeck-ncols") g_lsq_echeck_ncols = std::atoi(argv[++i]);
        else if (k == "--stageB-lsq-ls-min") g_lsq_ls_min = std::atof(argv[++i]);
        else if (k == "--stageB-lsq-wfix") g_lsq_wfix = true;
        else if (k == "--stageB-lsq-jac-reuse") g_lsq_jac_reuse = true;
        else if (k == "--apply-step") { applystep = argv[++i]; applyeps = std::stod(argv[++i]); }
#ifdef TRUMPET_LSQ_LM
        else if (k == "--stageB-lsq-lm") g_lsq_lm_mu = std::stod(argv[++i]);
        else if (k == "--stageB-lsq-lm-max") g_lsq_lm_max = std::stod(argv[++i]);
        else if (k == "--stageB-lsq-lm-min") g_lsq_lm_min = std::stod(argv[++i]);
#endif
        else if (k == "--stageB-lsq-w") { const std::string w_ = argv[++i]; if (w_ == "scalefree") g_lsq_wmode = 1; else if (w_ != "rowmax") { std::cerr << "FATAL: --stageB-lsq-w rowmax|scalefree\n"; return 1; } }
        else if (k == "--stageB-xform") stageBxform = argv[++i];
        else if (k == "--lsolve") lsolve = argv[++i];
        else if (k == "--pv2-coeffs") pv2coeffs = argv[++i];
        else if (k == "--pv2-dump") pv2dump = argv[++i];
        else if (k == "--pv2-expm1-test") pv2expm1 = argv[++i];
        else if (k == "--pv2") pv2on = true;
        else if (k == "--pv2-dm") pv2dm = argv[++i];
        else if (k == "--pv2-p0b") pv2p0b = argv[++i];
        else if (k == "--eqint-out") eqintout = argv[++i];
        else if (k == "--pv2-eqs") pv2eqs = argv[++i];
        else if (k == "--pv2-state") pv2state = argv[++i];
        else if (k == "--pv2-e0") pv2e0 = argv[++i];
        else if (k == "--pv2-resid") pv2resid = argv[++i];
        else if (k == "--pv2-sbdelta") pv2sbdelta = argv[++i];
        else if (k == "--ff-state") ffstate = argv[++i];
        else if (k == "--ff-e0") ffe0 = argv[++i];
        else if (k == "--probe-after") { probekmin = std::atoi(argv[++i]); probeout = argv[++i]; }
        else if (k == "--stageB-eval-test") { sbtestin = argv[++i]; sbtestout = argv[++i]; }
        else if (k == "--jac-dump-mpi") jacmpi = true;
        else if (k == "--defect-store") defstore = argv[++i];
        else if (k == "--defect") defapply = argv[++i];
        else if (k == "--horizon-live") horizonlive = true;
        else if (k == "--komar-betaphi") komarbphi = true;
        else if (k == "--hz-perturb") { hzp1 = std::stod(argv[++i]); hzp2 = std::stod(argv[++i]); }
        else if (k == "--hz-dump") hzdump = argv[++i];
        else if (k == "--fd-komar") fdkomar = argv[++i];
        else if (k == "--solve-out") solveout = argv[++i];
#endif
        else if (k == "--dump-jacobian") jacdump = argv[++i];
        else if (k == "--dump-rowmeta") rowmeta = argv[++i];
        else if (k == "--jac-fields") jacfields = argv[++i];
        else if (k == "--jac-eqs") jaceqs = argv[++i];
        else if (k == "--jac-interfaces") jacinterfaces = true;
        else if (k == "--jac-outer") jacouter = true;
        else if (k == "--jac-inner") jacinner = true;
        else if (k == "--jac-inner-mode") { jacinner = true;
                                            jacinnermode = argv[++i]; }
        else if (k == "--iso-parity") isoparity = argv[++i];
        else if (k == "--basis-probe") basisprobe = argv[++i];
        else if (k == "--jac-match") jacmatch = true;
        else if (k == "--jac-match-notower") { jacmatch = true;
                                               jacmatchnotower = true; }
        else if (k == "--seed-match") seedmatch = true;
        else if (k == "--jac-match-break") { jacmatch = true;
                                             jacmatchbreak = true; }
        else if (k == "--jac-recursion") { jacmatch = true; jacrec = true; }
        else if (k == "--amp-generic") ampgen = std::stod(argv[++i]);
        else if (k == "--jac-recursion-early") { jacmatch = true;
                                    jacrec = true; jacrecearly = true; }
        else if (k == "--jac-outer-full") jacouterfull = true;
        else if (k == "--jac-outer-full-dom") jacouterfulldom = std::stoi(argv[++i]);
        else if (k == "--jac-outer-rows") jacouterrows = argv[++i];
        else if (k == "--newton") donewton = true;
        else if (k == "--newton-max") { donewton = true;
                                        newtonmax = std::stoi(argv[++i]); }
        else if (k == "--newton-prec") { donewton = true;
                                         newtonprec = std::stod(argv[++i]); }
        else if (k == "--nexp") nexp = std::stod(argv[++i]);
        else if (k == "--newton-fields") { donewton = true;
                                           newtonfields = argv[++i]; }
        else if (k == "--inner-amp-dir") ampdir = argv[++i];
        else if (k == "--inner-amp-pin") amppin = argv[++i];
        else if (k == "--newton-delta") newtondelta = argv[++i];
        else if (k == "--eq-prefactor") eqpref = argv[++i];
        else if (k == "--tail-readout") tailout = true;
        else if (k == "--jac-outer-mixed") { jacmixed = true;
                                             jacmixlam = std::stod(argv[++i]); }
        else if (k == "--outer-perturb") outerpert = std::stod(argv[++i]);
        else if (k == "--outer-perturb-pow") outerpow = std::stoi(argv[++i]);
        else if (k == "--scale-ps") scalePS = std::stod(argv[++i]);
        else if (k == "--scale-ph") scalePH = std::stod(argv[++i]);
        else if (k == "--scale-br") scaleBR = std::stod(argv[++i]);
        else if (k == "--esht-nt2") eshtnt2 = true;
        else if (k == "--no-esht-nt2") eshtnt2 = false;
        else if (k == "--sdef") { sdef = true; sdefdelta = std::stod(argv[++i]); }
        else if (k == "--jj") { havejj = true; jjoverride = std::stod(argv[++i]); }
        else if (k == "--compact") compact = true;
        else if (k == "--bt-prof") { btpow = std::stod(argv[++i]);
                                     btamp = std::stod(argv[++i]); }
        else if (k == "--bt-ang") btang = std::stoi(argv[++i]);
        else if (k == "--bt-taper") bttaper = true;
        else if (k == "--phi-prof") { thC = std::stod(argv[++i]);
                                      thE = std::stod(argv[++i]);
                                      thP0 = std::stod(argv[++i]); }
        else if (k == "--throat") { throat = true;
                                    thA = std::stod(argv[++i]);
                                    thB = std::stod(argv[++i]);
                                    thD = std::stod(argv[++i]);
                                    tha0 = std::stod(argv[++i]);
                                    thb0 = std::stod(argv[++i]); }
        else if (k == "--br-prof") { brpow = std::stod(argv[++i]);
                                     bramp = std::stod(argv[++i]);
                                     brB = std::stod(argv[++i]); }
        else if (k == "--manufactured") manfile = argv[++i];
    }
    // ⚠ --physical-h acts only where the grade-1 seed is written (--seed-match
    // with --jac-recursion); anywhere else it would register and do nothing.
    if (g2u2) {
#ifndef THROATTH_HAS_U2
        if (rank == 0)
            std::cerr << "FATAL: --grade2-u2: this binary's throat header has"
                         " no grade-2 u2 rows (throat_emit.py --grade2-u2)\n";
        MPI_Finalize();
        return 1;
#endif
        if (!physh || !balancel2 || !maximality || g1replace || jacaxisres
            || droptephi || jacrecearly) {
            if (rank == 0)
                std::cerr << "FATAL: --grade2-u2 needs --physical-h, "
                             "--balance-l2 and --maximality, and refuses "
                             "--grade1-replace, --jac-axisres, --drop-tephi, "
                             "--jac-recursion-early\n";
            MPI_Finalize();
            return 1;
        }
    }
    if (physh && !(seedmatch && jacrec)) {
        if (rank == 0)
            std::cerr << "FATAL: --physical-h needs --seed-match and "
                         "--jac-recursion (the grade-1 seed it rescales)\n";
        MPI_Finalize();
        return 1;
    }
#ifdef TRUMPET_BULK2
    // ⚠ ROUND 342 (research round 671, STAGE_A_SPEC.md): --stageA REPLACES the inherited throat -- the matching
    // unknowns G / H, SBAL, UU (u2), the grade-0/1 theta-ODE (--jac-recursion), TBAL, TESIG, TSIGU, TESHT, TMAX and the
    // old C0 / C1 rows.  Every flag that registers any of them is refused rather than silently combined.
    if (!stageA.empty() && (!thetapad || jacdump.empty() || jacmatch || jacinner || jacrec || balancel2 || maximality
                            || g2u2 || physh || seedmatch)) {
        if (rank == 0)
            std::cerr << "FATAL: --stageA needs --theta-pad and --dump-jacobian, and refuses --jac-match*, --jac-inner*, "
                         "--jac-recursion*, --balance-l2, --maximality, --grade2-u2, --physical-h, --seed-match (the "
                         "inherited throat it replaces)\n";
        MPI_Finalize();
        return 1;
    }
    if (!sbtestin.empty()) {
        // ⚠ ROUND 345 gate (iii-a): the generated evaluator alone, on states from a file -- no system is built
        if (stageB.empty()) { std::cerr << "FATAL: --stageB-eval-test needs --stageB DATA\n"; MPI_Finalize(); return 1; }
        SBE_EVAL ev(stageB);
        std::ifstream fin(sbtestin);
        std::ofstream fo(sbtestout);
        fo << std::setprecision(17);
        int ns = 0;
        double Jv;
        while (fin >> Jv) {
            std::vector<double> u(ev.NU);
            for (double& v : u) fin >> v;
            std::vector<double> rv, mv, Jr, Jm;
            ev.values(u, Jv, rv, mv);
            const double tv = ev.tval, tm = ev.tmatch;
#ifdef TRUMPET_STAGEB_MELLIN
            ev.precompute_jacobian(u);                          // M4d: collective (every rank runs this test)
#endif
            ev.jacobian(u, Jv, Jr, Jm);
            fo << "STATE " << ns << " " << ev.NROW << " " << ev.NMK << " " << ev.NU << " " << tv << " " << tm << " " << ev.tjac << "\n";
            for (double v : rv) fo << v << "\n";
            for (double v : mv) fo << v << "\n";
            for (double v : Jr) fo << v << "\n";
            for (double v : Jm) fo << v << "\n";
            if (rank == 0)
                std::cout << "#  --stageB-eval-test: state " << ns << "  values " << tv << " s, matching " << tm
                          << " s, Jacobian " << ev.tjac << " s\n";
            ns++;
        }
        MPI_Finalize();
        return 0;
    }
    if (!stageBxform.empty() && stageB.empty()) {     // round 349
        if (rank == 0) std::cerr << "FATAL: --stageB-xform needs --stageB\n";
        MPI_Finalize();
        return 1;
    }
    if (!stageB.empty() && (!stageA.empty() || !thetapad || jacmatch || jacinner || jacrec || balancel2 || maximality
                            || g2u2 || physh || seedmatch)) {
        if (rank == 0)
            std::cerr << "FATAL: --stageB needs --theta-pad and refuses --stageA and the inherited throat flags\n";
        MPI_Finalize();
        return 1;
    }
#endif

    // ---- A1's manufactured data (round 125) -------------------------------
    // The generator writes, per collocation point, the six FIELD values and the
    // exact value of each emitted EQUATION on them.  Filling the fields from
    // the table and comparing Kadath's residual against the tabulated source
    // measures the evaluation error and nothing else: the fields are not a
    // solution, and the source is what makes them one.
    std::map<long long, std::vector<double> > mandata;
    long man_installed = 0, man_missing = 0;
    std::vector<std::string> manfields, maneqs;
    double man_n = 0.0, man_J = 0.0;
    if (!manfile.empty()) {
        std::ifstream mf(manfile);
        if (!mf) {
            if (rank == 0) std::cerr << "FATAL: cannot open " << manfile << "\n";
            MPI_Finalize();
            return 1;
        }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            std::string key; is >> key;
            if (key == "fields") { std::string w; while (is >> w) manfields.push_back(w); }
            else if (key == "eqs") { std::string w; while (is >> w) maneqs.push_back(w); }
            else if (key == "n") is >> man_n;
            else if (key == "J") is >> man_J;
            else if (key == "val") {
                int d, i, jj; is >> d >> i >> jj;
                std::vector<double> v; double x;
                while (is >> x) v.push_back(x);
                mandata[(static_cast<long long>(d) * 100000LL
                         + static_cast<long long>(i) * 1000LL + jj)] = v;
            }
        }
        if (rank == 0)
            std::cout << "#   manufactured: " << mandata.size() << " points, "
                      << manfields.size() << " fields, " << maneqs.size()
                      << " equations, n = " << man_n << ", J = " << man_J << "\n";
    }

    TrumpetIO::Table t;
    try {
        t = TrumpetIO::read_table(argv[1]);
    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << "FATAL: " << e.what() << "\n";
        MPI_Finalize();
        return 1;
    }
    const int ndom = static_cast<int>(t.doms.size());
    const int dlast = ndom - 1;

    std::vector<double> bounds;
    std::vector<Dim_array> res;
    std::vector<bool> logshell;
    for (int d = 0; d < ndom; d++) {
        logshell.push_back(t.doms[d].kind == "log");
        bounds.push_back(t.doms[d].r_int);
        Dim_array n(2);
        n.set(0) = t.doms[d].nbr;
        n.set(1) = ntheta;
        res.push_back(n);
    }
    Point centre(2);
    centre.set(1) = 0.0;
    centre.set(2) = 0.0;
    Trumpet::Space_polar_trumpet space(CHEB_TYPE, centre, res, bounds, logshell);
#ifdef TRUMPET_BULK2
    // ⚠ ROUND 341 (research round 670): the per-basis THETA PAD (Celephais core, Domain_polar_shell / _compact::
    // set_theta_pad), set on every polar domain BEFORE any variable or equation is registered -- the unknown and tau
    // counts are taken then.  Depth = the power of sin th in the field's representation (round 340): 1 for the scalar
    // bases (q = sin^2 th q~), 2 for COS_ODD (Q = sin^4 th QB).  The domains are the space's own heap objects; the
    // const_cast only reaches the per-instance setter.
    // ⚠ ROUND 393: --eqfn-plain registers EQFN unweighted in theta -- only meaningful on the regular emission (TRUMPET_EQREG), where
    // E_q carries no explicit 1/sin^4; on any other emission the unweighted row is singular on the axis, so it is refused.
    if (eqfnplain) {
#ifndef TRUMPET_EQREG
        std::cerr << "FATAL: --eqfn-plain needs the regular E_q emission (finiteJ_probe_bulk2_sxqr, TRUMPET_EQREG)\n";
        return 1;
#endif
        if (eqfnsin2 || eqfndrop) {
            std::cerr << "FATAL: --eqfn-plain, --eqfn-sin2 and --eqfn-sin2-droptop are alternatives\n";
            return 1;
        }
    }
    if (thetapad) {
        if (!eqfnsin2 && !eqfnplain) {
            std::cerr << "FATAL: --theta-pad needs --eqfn-sin2 (EQFN = multsint(multsint(EQFN)), COS_EVEN, padded once) or --eqfn-plain\n";
            return 1;
        }
        const int pads[4][2] = {{COS_EVEN, 1}, {SIN_EVEN, 1}, {SIN_ODD, 1}, {COS_ODD, 2}};
        for (int d = 0; d < space.get_nbr_domains(); d++) {
            Kadath::Domain* dm = const_cast<Kadath::Domain*>(space.get_domain(d));
            auto* sh = dynamic_cast<Kadath::Domain_polar_shell*>(dm);
            auto* cp = dynamic_cast<Kadath::Domain_polar_compact*>(dm);
            if (!sh && !cp) {
                std::cerr << "FATAL: --theta-pad: domain " << d << " is not a polar shell / compact domain\n";
                return 1;
            }
            for (const auto& pb : pads) {
                if (sh) sh->set_theta_pad(pb[0], pb[1]);
                else cp->set_theta_pad(pb[0], pb[1]);
            }
        }
        if (rank == 0)
            std::cout << "#  --theta-pad: COS_EVEN 1, SIN_EVEN 1, SIN_ODD 1, COS_ODD 2 on all " << space.get_nbr_domains()
                      << " polar domains\n";
    }
#endif
#ifdef TRUMPET_BULK2
    // ⚠ ROUND 357 (research round 703): the expm1 operator's gate (pv2_ops.hpp), on this run's own space, then exit
    if (!pv2expm1.empty()) {
        std::ostringstream os;
        const double w = pv2::expm1_selftest(space, space.get_nbr_domains() - 1, os);
        if (rank == 0) {
            std::ofstream fo(pv2expm1);
            fo << os.str() << "  worst " << std::setprecision(3) << w << "\n";
            std::cout << os.str() << "#  --pv2-expm1-test: worst " << w << " -> " << pv2expm1 << "\n";
        }
        MPI_Finalize();
        return 0;
    }
#endif

    // The compact domain carries r = infinity, where the seed's R/r and C r/R^3
    // are 0/0 in floating point.  The probe therefore runs on the SHELLS only
    // and says so, rather than reporting a NaN as a small number.
    const int dtop = compact ? dlast : dlast - 1;
    if (compact && !clean) {
        // ⚠ the smoke battery reads RR, which is r and is infinite in the
        // compact domain.  Refused rather than run: a battery of inf is not a
        // failure it would report, it is a battery that cannot discriminate.
        if (rank == 0)
            std::cerr << "FATAL: --compact requires --clean; the smoke battery "
                         "reads RR = r, which is infinite there.\n";
        MPI_Finalize();
        return 8;
    }
    std::cout << "# finiteJ_probe  ntheta=" << ntheta << "  shells 0.." << dtop
              << " of " << ndom << " domains  perturb=" << perturb << "\n";
    emit("FJP_ntheta", ntheta);
    emit("FJP_domains_probed", dtop + 1);
    emit("FJP_perturb", perturb);
    emit("FJP_table_noise", tablenoise);

    const double M = t.M;
    const double C = 3.0 * std::sqrt(3.0) * M * M / 4.0;

    Scalar PS(space), PH(space), QF(space), BR(space), BT(space), QB(space);
    g_qf_scalar = &QF;                                                // round 1365 (--qf-u2): the decoded d2 QF read by qfu2_dump
#ifdef TRUMPET_CHI_UNKNOWN
    // chi promoted to an unknown (research round 554 ruling 1).  Seeded from the
    // product AFTER the defs are registered -- see the CH seed block below --
    // because the product is D0048, which the emission already builds, so the
    // seed is Kadath's own evaluation and not a second transcription of it.
    Scalar CH(space);
#endif
    Scalar RR(space), ST(space), CT(space), C2(space), H2(space), L2(space),
           CX(space), SQ(space), T7(space), ONE(space);
    // Every domain must be allocated even though the system covers only the
    // shells: a Scalar with an unallocated domain segfaults inside add_cst.
    for (int d = 0; d < ndom; d++) {
        const Kadath::Domain* dm = space.get_domain(d);
        Val_domain& vps = PS.set_domain(d);
        Val_domain& vph = PH.set_domain(d);
        Val_domain& vqf = QF.set_domain(d);
        Val_domain& vbr = BR.set_domain(d);
        Val_domain& vbt = BT.set_domain(d);
        Val_domain& vqb = QB.set_domain(d);
#ifdef TRUMPET_CHI_UNKNOWN
        // ⚠ every domain, even those the system does not cover: an unallocated
        // domain segfaults inside add_cst/add_var.
        // ⚠⚠ AND NOT IDENTICALLY ZERO.  Round 261: seeding CH to 0.0 here made
        // the read of `D0085 = dr(CH)` segfault inside finiteJ_register -- an
        // all-zero Val_domain has no coefficient space for dr to differentiate,
        // and the six fields never hit it because all six have nonzero seeds.
        // The value planted here is a PLACEHOLDER; the physical seed is written
        // just below, from the backbone's own closed form.
        CH.set_domain(d) = 1.0;
#endif
        Val_domain& vrr = RR.set_domain(d);
        Val_domain& vst = ST.set_domain(d);
        Val_domain& vct = CT.set_domain(d);
        Val_domain& vc2 = C2.set_domain(d);
        Val_domain& vh2 = H2.set_domain(d);
        Val_domain& vl2 = L2.set_domain(d);
        Val_domain& vcx = CX.set_domain(d);
        Val_domain& vsq = SQ.set_domain(d);
        Val_domain& vt7 = T7.set_domain(d);
        Val_domain& von = ONE.set_domain(d);
        for (Val_domain* v : {&vps, &vph, &vqf, &vbr, &vbt, &vqb, &vrr, &vst, &vct, &vc2, &vh2, &vl2, &vcx, &vsq, &vt7, &von})
            v->allocate_conf();
        Index idx(dm->get_nbr_points());
        do {
            const int i = idx(0);
            if (d == dlast) {                    // the compact domain
                if (!compact) {
                    for (Val_domain* v : {&vps, &vph, &vqf, &vbr, &vbt, &vqb,
                                          &vrr, &vst, &vct, &vc2, &vh2, &vl2, &vcx, &vsq, &vt7, &von})
                        v->set(idx) = 0.0;
                    continue;
                }
                // the SAME seed, written in the table's own columns so that
                // nothing is 0/0 -- see --compact above
                const double Wc = t.pts[d][i].W;
                const double Rc = t.pts[d][i].Rr;
                const double uc = t.pts[d][i].oor;
                const double thc = dm->get_coloc(2)(idx(1));
                vps.set(idx) = Rc;
                vph.set(idx) = Wc * Rc;
                vqf.set(idx) = 0.0;
                vbr.set(idx) = C * uc * uc / (Rc * Rc * Rc);
                vbt.set(idx) = 0.0;
                vqb.set(idx) = 0.0;
                // ⚠ the scaffolding fields are NOT extended.  RR is r, which is
                // infinite here, and the smoke battery that uses it is off under
                // --clean; --compact requires --clean for that reason and the
                // check is below.  ST/CT and friends are angular and carry over.
                vrr.set(idx) = (uc > 0.0) ? 1.0 / uc : 0.0;
                vst.set(idx) = std::sin(thc);
                vct.set(idx) = std::cos(thc);
                vc2.set(idx) = std::cos(2.0 * thc);
                vh2.set(idx) = 0.0;
                vl2.set(idx) = 0.0;
                vcx.set(idx) = 0.0;
                vsq.set(idx) = (1.0 - std::cos(2.0 * thc)) / 2.0;
                vt7.set(idx) = std::sin(2.0 * thc) / 2.0;
                von.set(idx) = 1.0;
                continue;
            }
            const double rr = t.pts[d][i].r;
            // a fixed hash of (d, i) so the pattern is identical run to run and
            // the only thing varying between runs is the amplitude
            auto jitter = [&](int salt) {
                if (tablenoise == 0.0)
                    return 1.0;
                unsigned h = 2166136261u;
                for (int x : {d, i, salt}) {
                    h ^= static_cast<unsigned>(x);
                    h *= 16777619u;
                }
                return 1.0 + tablenoise * (2.0 * (h / 4294967296.0) - 1.0);
            };
            const double W = t.pts[d][i].W * jitter(1);
            const double R = t.pts[d][i].Rr * rr * jitter(2);   // Rr is R/r
            const double th = dm->get_coloc(2)(idx(1));
            // the J = 0 seed, exactly as round 102 verified it symbolically
            vps.set(idx) = R / rr;
            vph.set(idx) = W * R / rr;
            vqf.set(idx) = 0.0;
            vbr.set(idx) = C * rr / (R * R * R);
            vbt.set(idx) = 0.0;
            vqb.set(idx) = 0.0;
            vrr.set(idx) = rr;
            vst.set(idx) = std::sin(th);
            vct.set(idx) = std::cos(th);
            vc2.set(idx) = std::cos(2.0 * th);
            // lap2(r^2 cos2th) = (n^2 - m^2) r^{n-2} cos = 0 exactly
            vh2.set(idx) = rr * rr * std::cos(2.0 * th);
            // lap(r^2 P_2(cos th)) = 0 exactly;  P_2 = (1 + 3cos2th)/4
            vl2.set(idx) = rr * rr * (1.0 + 3.0 * std::cos(2.0 * th)) / 4.0;
            // the TARGET of the cot-theta construction, built pointwise purely
            // as a comparison value -- it is never differentiated
            vcx.set(idx) = (std::sin(th) == 0.0) ? 0.0
                           : (std::cos(th) / std::sin(th)) * std::cos(2.0 * th);
            // A field that VANISHES on the axis, so cot(theta)*X is finite
            // there: X = sin^2 = (1 - cos2th)/2, and cot*X = sin(2th)/2.
            vsq.set(idx) = (1.0 - std::cos(2.0 * th)) / 2.0;
            vt7.set(idx) = std::sin(2.0 * th) / 2.0;
            von.set(idx) = 1.0;
            if (!mandata.empty()) {
                // ⚠ the SIX UNKNOWNS only.  RR/ST/CT/... are the probe's own
                // comparison scaffolding and stay as built; overwriting them
                // would change what the diagnostics mean.
                auto it = mandata.find(static_cast<long long>(d) * 100000LL
                                       + static_cast<long long>(i) * 1000LL
                                       + idx(1));
                if (it != mandata.end() && it->second.size() >= 6) {
                    const std::vector<double>& v = it->second;
                    vps.set(idx) = v[0];  vph.set(idx) = v[1];
                    vqf.set(idx) = v[2];  vbr.set(idx) = v[3];
                    vbt.set(idx) = v[4];  vqb.set(idx) = v[5];
                    man_installed++;
                } else {
                    man_missing++;
                }
            }
        } while (idx.inc());
    }
    // the control: a perturbation of the seed must NOT annihilate the equations
    if (perturb != 0.0) {
        for (int d = 0; d <= dtop; d++)
            PH.set_domain(d) = PH(d) * (1.0 + perturb);
    }
    // ---- THE DECLARED ANGULAR BASES (research round 313 ruling 1) ---------
    //
    // Kadath tags a sum with its FIRST operand's theta basis without checking
    // that the two agree (round 111), so a sum of unlike bases is silently
    // mistagged and every coefficient-space operation taken of it afterwards is
    // wrong.  The emitter's basis lattice sweeps all 4096 declarations of the
    // six unknowns and reports which leave NO mixed sum: QF = COS_EVEN and
    // QB = COS_ODD are forced by the emitted structure alone.
    //
    // beta~^theta is SIN_EVEN (round 314): it carries one theta index, so it is
    // odd under theta -> pi - theta (round 219 S9/S13), and it vanishes on the
    // axis (rounds 247-255), which is a SIN basis; sin(2k theta) is the odd one
    // of the two.  That is the lattice's row 1, reached from a premise the
    // lattice does not share.  beta~^r keeps std_base().
    //
    // ⚠ The J = 0 seed is BLIND to this: beta~^theta = 0 there, so the
    // residuals cannot distinguish it from any other choice.  The derivation
    // and the lattice carry it; the acceptance test does not.  The header
    // records which, and the declaration check below is what keeps the run and
    // the analysis in step.
    // ---- --basis-probe: plant the fields, BEFORE the bases are declared -----
    // ⚠ ORDER.  The plant has to happen before std_base()/std_anti_base() so
    // that the values are transformed by the base under test.  Planting after
    // would transform them with whatever base was already set and the run would
    // report on the wrong object while looking identical.
    if (!basisprobe.empty()) {
        const bool ampB  = (basisprobe == "B" || basisprobe == "WB");
        const bool wrong = (basisprobe == "WA" || basisprobe == "WB");
        Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
        int fam[6] = {0, 0, 0, 0, 2, 1};   // 0 COS_EVEN, 1 COS_ODD, 2 SIN_EVEN
        const int cnt[6] = {ntheta, ntheta, ntheta, ntheta,
                            ntheta - 2, ntheta - 1};
        if (wrong) { fam[4] = 0; fam[5] = 2; }
        for (int q = 0; q < 6; q++)
            for (int d = 0; d < ndom; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                Val_domain& v = fp[q]->set_domain(d);
                v.allocate_conf();
                Index ix(dm->get_nbr_points());
                do {
                    const double th = dm->get_coloc(2)(ix(1));
                    double acc = 0.0;
                    for (int k = 0; k < cnt[q]; k++) {
                        const double a = ampB ? double(k + 1) : 1.0;
                        acc += a * (fam[q] == 0 ? std::cos(2.0 * k * th)
                                  : fam[q] == 1 ? std::cos((2.0 * k + 1.0) * th)
                                                : std::sin(2.0 * (k + 1) * th));
                    }
                    v.set(ix) = acc;
                } while (ix.inc());
            }
        emit("FJP_basis_probe_ampB", ampB ? 1.0 : 0.0);
        emit("FJP_basis_probe_wrong", wrong ? 1.0 : 0.0);
        if (rank == 0)
            std::cout << "# ⚠ --basis-probe " << basisprobe
                      << ": the six fields are PLANTED.  No residual, no"
                         " acceptance test and no Jacobian VALUE from this run"
                         " means anything -- only the inner-row RHS does.\n";
    }
    for (Scalar* s : {&PS, &PH, &QF, &BR, &RR, &ST, &CT, &C2, &H2, &L2,
                      &CX, &SQ, &T7, &ONE})
        s->std_base();
#ifdef TRUMPET_CHI_UNKNOWN
    // ⚠ COS_EVEN, and that is the DECLARED basis (FIELD_BASIS['CH'] in
    // finiteJ_emit.py, derived there): chi is a scalar whose defining product is
    // (COS_EVEN)*(COS_EVEN*COS_EVEN + SIN_EVEN*SIN_EVEN), both halves COS_EVEN.
    // It does NOT vanish on the axis -- beta^theta cot theta is finite there --
    // which is why AXIS_ORDER['CH'] is 0 and no divsint may be applied to it.
    // ⚠ THE PHYSICAL CH SEED, from the backbone's own closed form.
    //   chi = -(psi^2/Phibar)[beta^r d_r log(psi^2 r) + beta^th (d_th log psi^2
    //                                                            + cot th)]
    // and on the J = 0 backbone psi^2 = R/r exactly, so psi^2 r = R(r) and
    //   d_r log(psi^2 r) = R'/R = W/r   since dR/dr = R W / r,
    // with beta^th = 0 there.  So  CH = -(PS/PH) BR (W/r), which is a closed
    // form in quantities this run already has -- no quadrature, no fit.
    //
    // ⚠ THAT THIS IS A SECOND TRANSCRIPTION IS THE POINT, NOT A DEFECT.  The
    // first design planted the seed by READING D0048 (the emission's own
    // product) after registration, which would have made the J = 0 control a
    // tautology -- CH would equal the product by construction.  Seeding from the
    // independent closed form instead makes `max|CH - D0048|` a comparison of
    // two evaluations that can disagree, which is what research asked for: the
    // new unknown must reproduce the product on the backbone TO THE TRUNCATION.
    //
    // ⚠ The compactified domain's last node has r = infinity, where W/r -> 0;
    // guarded, because a non-finite seed propagates into every def.
    for (int d = 0; d <= dtop; d++) {
        Val_domain& vc = CH.set_domain(d);
        Index ix(space.get_domain(d)->get_nbr_points());
        do {
            const double rr = t.pts[d][ix(0)].r;
            const double W = t.pts[d][ix(0)].W;
            double v = 0.0;
            if (std::isfinite(rr) && rr > 0.0) {
                const double ps = PS(d)(ix), ph = PH(d)(ix), br = BR(d)(ix);
                if (std::isfinite(ps) && std::isfinite(ph) && ph != 0.0
                    && std::isfinite(br))
                    v = -(ps / ph) * br * (W / rr);
            }
            vc.set(ix) = std::isfinite(v) ? v : 0.0;
        } while (ix.inc());
    }
    // ⚠ --chi-seed OVERRIDES the backbone closed form with D0048 evaluated on a
    // STATE by an earlier run.  Planted HERE, before add_var, which is the only
    // place the system will honour it (see the --chi-seed declaration).
    if (!chiseed.empty()) {
        std::ifstream cf(chiseed);
        if (!cf) {
            if (rank == 0)
                std::cerr << "FATAL: cannot open --chi-seed " << chiseed << "\n";
            MPI_Finalize();
            return 5;
        }
        long got = 0;
        std::string ln;
        while (std::getline(cf, ln)) {
            if (ln.empty() || ln[0] != 'D') continue;
            std::istringstream is(ln);
            std::string tag, nm;
            int d, ir, ith;
            // ⚠ r AND theta ARE READ AS STRINGS AND DISCARDED.  The compactified
            // domain's last node has r = "inf" in the dump (NOTES 10.4), and
            // `>> double` on that token fails on this libstdc++ -- which lost
            // exactly the 13 theta points at that node, 1066 of 1079, and the
            // count check is what caught it.  The values are addressed by
            // (d, ir, ith); the coordinates are decoration.
            std::string rr, tt;
            double v;
            if (!(is >> tag >> nm >> d >> ir >> ith >> rr >> tt >> v)) continue;
            if (nm != "P48" || d < 0 || d > dtop) continue;
            Index ix(space.get_domain(d)->get_nbr_points());
            for (int k = 0; k < ir + ith * space.get_domain(d)->get_nbr_points()(0); k++)
                ix.inc();
            CH.set_domain(d).set(ix) = std::isfinite(v) ? v : 0.0;
            got++;
        }
        // ⚠ Round 236: a flag that silently does nothing produces a number, not
        // an error.  The count is asserted against the grid, not trusted.
        long want = 0;
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            want += static_cast<long>(dm->get_nbr_points()(0))
                    * dm->get_nbr_points()(1);
        }
        if (rank == 0)
            std::cout << "#  --chi-seed: " << got << " of " << want
                      << " points planted from " << chiseed
                      << (got == want ? "  OK\n" : "  ⚠ INCOMPLETE\n");
        emit("FJP_chi_seed_points", double(got));
        emit("FJP_chi_seed_want", double(want));
        if (got != want) {
            if (rank == 0)
                std::cerr << "FATAL: --chi-seed planted " << got << " of "
                          << want << " points\n";
            MPI_Finalize();
            return 5;
        }
    }
    CH.std_base();
#endif
    BT.std_anti_base(1);                       // SIN_EVEN, read back below
    if (breakbasis)
        QB.std_base();                         // deliberately not the declared one
    else
        QB.std_anti_base();                    // COS_ODD, read back below

    // is the seed the one that was verified?  R(throat) must be 3M/2.
    {
        double rmin = 1e300, Rmin = 0.0;
        for (std::size_t i = 0; i < t.pts[0].size(); i++)
            if (t.pts[0][i].r < rmin) { rmin = t.pts[0][i].r; Rmin = t.pts[0][i].Rr * rmin; }
        emit("FJP_R_at_inner", Rmin);
        emit("FJP_R_over_1p5M", Rmin / (1.5 * M));
    }

    // ---- THE SEED PERTURBATION -------------------------------------------
    if (seedperturb != 0.0) {
        const std::pair<const char*, Scalar*> unk[] = {
            {"PS", &PS}, {"PH", &PH}, {"QF", &QF},
            {"BR", &BR}, {"BT", &BT}, {"QB", &QB}};
        double supmax = 0.0;
        // pass 1: the raw profile's sup norm over the probed domains
        for (int pass = 0; pass < 2; pass++) {
            for (const auto& f : unk) {
                if (pfield != "all" && pfield != f.first)
                    continue;
                double wgt = 1.0;
                if (!pmix.empty()) {
                    std::stringstream ss(pmix);
                    std::string tok;
                    for (int q = 0; q <= (&f - unk); q++)
                        if (!std::getline(ss, tok, ','))
                            tok = "1";
                    wgt = std::stod(tok);
                }
                const bool isBT = std::string(f.first) == "BT";
                const bool isQB = std::string(f.first) == "QB";
                for (int d = 0; d <= dtop; d++) {
                    const Kadath::Domain* dm = space.get_domain(d);
                    Index ix(dm->get_nbr_points());
                    do {
                        const double rr = t.pts[d][ix(0)].r;
                        // ⚠ THE RADIAL PROFILE IS NOT COMPACT-SAFE.  0.15 r^2
                        // at the compact domain's r = infinity node makes the
                        // pass-0 sup norm infinite, so pass 1 plants
                        // eps * v / inf = 0 EVERYWHERE and NaN at the node
                        // itself -- the flag silently perturbs nothing.  Same
                        // guard the explicit throat profiles already carry.
                        if (!std::isfinite(rr))
                            continue;
                        const double th = dm->get_coloc(2)(ix(1));
                        const double rad = 0.5 + 0.35 * rr + 0.15 * rr * rr;
                        double ang;
                        if (isBT)                       // SIN_EVEN
                            ang = std::sin(2.0 * th) + 0.4 * std::sin(4.0 * th);
                        else if (isQB)                  // COS_ODD
                            ang = std::cos(th) + 0.3 * std::cos(3.0 * th);
                        else                            // COS_EVEN
                            ang = 0.6 + 0.3 * std::cos(2.0 * th)
                                  + 0.1 * std::cos(4.0 * th);
                        const double v = rad * ang;
                        if (pass == 0)
                            supmax = std::max(supmax, std::fabs(v));
                        else
                            f.second->set_domain(d).set(ix) +=
                                wgt * seedperturb * v / supmax;
                    } while (ix.inc());
                }
            }
            if (pass == 0 && supmax == 0.0)
                break;
        }
        emit("FJP_seed_perturb", seedperturb);
        if (rank == 0)
            std::cout << "#   seed perturbed: field " << pfield
                      << ", sup-norm " << seedperturb << "\n";
    }

#ifdef TRUMPET_BULK2
    // ⚠ ROUND 347 gate (iv-b): a KNOWN theta-dependent degenerate surface -- BR *= 1 + E1 cos 2th, BT += E2 sin 2th in every
    // domain (COS_EVEN / SIN_EVEN kept), so 1 - PS^4 e^{2q} (BR^2 + r^2 BT^2) / PH^2 = 0 moves off the sphere
    if (hzp1 != 0.0 || hzp2 != 0.0) {
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                const double th = dm->get_coloc(2)(ix(1));
                BR.set_domain(d).set(ix) *= 1.0 + hzp1 * std::cos(2.0 * th);
                BT.set_domain(d).set(ix) += hzp2 * std::sin(2.0 * th);
            } while (ix.inc());
        }
        if (rank == 0) std::cout << "#  --hz-perturb: BR *= 1 + " << hzp1 << " cos 2th, BT += " << hzp2 << " sin 2th\n";
    }
#endif
    // ⚠ Read the bases back rather than trusting the std_base_* call: the
    // whole round turns on which basis each field actually carries, and
    // std_base_*_spher() throws on this space, so "the call exists" is not
    // evidence that it did what is wanted.
    {
        auto bname = [](int b) {
            switch (b) {
                case COS_EVEN: return "COS_EVEN";
                case COS_ODD: return "COS_ODD";
                case SIN_EVEN: return "SIN_EVEN";
                case SIN_ODD: return "SIN_ODD";
                default: return "other";
            }
        };
        const std::pair<const char*, Scalar*> fl[] = {
            {"PS", &PS}, {"PH", &PH}, {"QF", &QF},
            {"BR", &BR}, {"BT", &BT}, {"QB", &QB}, {"ones", &ONE}};
        int mismatch = 0;
        for (const auto& f : fl) {
            const Array<int>* b1 =
                (*f.second)(dtop).get_base().get_base_1d(1);
            const std::string got = b1 ? bname((*b1)(0)) : "none";
            // ⚠ and it must be what the emitter's basis lattice ASSUMED.  That
            // analysis decided every sum ordering in the header; if the run
            // registers a different basis the analysis describes a different
            // system, and nothing downstream means what it says.
            std::string want;
            for (const auto& d : Trumpet::finiteJ_declared_basis())
                if (std::string(d.first) == f.first)
                    want = d.second;
            const bool bad = !want.empty() && want != got;
            if (bad)
                mismatch++;
            if (rank == 0)
                std::cout << "#   registered basis  " << std::left
                          << std::setw(6) << f.first << std::setw(10) << got
                          << (want.empty() ? "" : "declared " + want)
                          << (bad ? "   <-- MISMATCH" : "") << "\n";
        }
        emit("FJP_basis_mismatch", static_cast<double>(mismatch));
        if (mismatch && !nobasischeck) {
            if (rank == 0)
                std::cerr << "FATAL: " << mismatch
                          << " field(s) registered in a basis the emission was "
                             "not analysed under\n";
            MPI_Finalize();
            return 4;
        }
        if (mismatch && rank == 0)
            std::cout << "#   --no-basis-check: continuing under the WRONG "
                         "basis so the residuals can be read there too\n";
    }

    if (!gridout.empty() && rank == 0) {
        std::ofstream g(gridout);
        g << "# collocation grid written by finiteJ_probe --dump-grid\n";
        g << "version 1\nntheta " << ntheta << "\nndom " << ndom
          << "\ndtop " << dtop << "\n";
        g << std::setprecision(17);
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                g << "grid " << d << " " << ix(0) << " " << ix(1) << " "
                  << t.pts[d][ix(0)].r << " " << dm->get_coloc(2)(ix(1)) << "\n";
            } while (ix.inc());
        }
        std::cout << "# grid written to " << gridout << "\n";
    }

    // ---- --jac-match: the angular basis profiles and the unknowns ---------
    // ⚠ DECLARED BEFORE `syst` ON PURPOSE.  add_var(name, double&) stores a
    // POINTER; the storage must outlive the system, and a vector that is later
    // grown would invalidate every one of them silently.  Sized once, here.
    const int NCE = ntheta;        // COS_EVEN   cos(2k th),      k = 0 .. nt-1
    const int NCO = ntheta - 1;    // COS_ODD    cos((2k+1) th),  k = 0 .. nt-2
    const int NSE = ntheta - 2;    // SIN_EVEN   sin(2k th),      k = 1 .. nt-2
    const int NG  = 4 * NCE + NSE + NCO;   // grade-0   = 6nt - 3
    const int NT  = NSE + NCO;             // tower     = 2nt - 3
    // ⚠ THE GRADE-1 BLOCK IS ANOTHER NG, and it is sized here with the rest
    // for the same reason: add_var stores a POINTER, and a vector grown later
    // would invalidate every one of them silently.  Research round 511 ruling
    // (1): G_1 is the same Kadath object as G, extended -- a second block of
    // scalar matching unknowns in the same parity classes, not fields on a
    // 1-D angular space and not add_cst.
    std::vector<double> matchv(NG + NT + NG, 0.0);
    // ⚠ ROUND 195: SEED THE MATCHING AMPLITUDES.  Round 194's residual was read
    // with every G at zero, where the C1 row's residual is dr(F) itself whatever
    // the profile is -- so restoring the radial factor could not have shown up
    // there.  The amplitudes must carry the seed's own values for the residual
    // to mean anything.  At J = 0 the seed is theta-independent, so only mode 0
    // of each COS_EVEN family is nonzero and BT, QB are zero exactly.
    //   G = F(r_m) / r_m^{g0},  matchv laid out PS, PH, QF, BR, BT, QB in the
    //   registration order of the row loop below.
    if (jacmatch && seedmatch) {
        const double rm  = t.pts[0][0].r;
        const double Wm  = t.pts[0][0].W;
        const double Rm  = t.pts[0][0].Rr;
        const double om  = t.pts[0][0].oor;
        const double ne  = nexp;
        matchv[0]        = Rm * rm;                             // PS,  g0 = -1
        matchv[NCE]      = Wm * Rm * std::pow(rm, 1.0 - ne);    // PH,  g0 = n-1
        matchv[2 * NCE]  = 0.0;                                 // QF,  q = 0
        matchv[3 * NCE]  = (C * om * om / (Rm * Rm * Rm)) / rm; // BR,  g0 = +1
        if (rank == 0)
            std::cout << std::setprecision(17)
                      << "# seed-match at r_m = " << rm
                      << "  G_PS = " << matchv[0]
                      << "  G_PH = " << matchv[NCE]
                      << "  G_BR = " << matchv[3 * NCE] << "\n";
        // ⚠ THE GRADE-1 AMPLITUDES, from round 176's monomial curve
        // (throat_wrho.py:188-190), research round 513 ruling 3:
        //     u1 = sqrt2/4 w0    P1 = -sqrt2/3 w0    b1 = -3 sqrt2/2 w0
        //     B2 = Q1 = q1 = 0   at J = 0,   w0 = W0 on the deep layout
        // The UNKNOWNS are not those: the reconstruction in throatth_eqs.hpp
        // reads psi2's Ser as e^{2uh}/r and e^{2uh}/r . 2u1, and Phb's as
        // Ph_/r and Ph_ P1/r, so
        //     H_PS = 2 G_PS u1     H_PH = G_PH P1     H_BR = G_BR b1
        // and the other three are zero.  At J = 0 the seed is spherical, so
        // only mode 0 of each COS_EVEN family carries anything and ACE00 = 1,
        // which makes the mode-0 coefficient the value itself.
        // ⚠ Round 195's lesson: a residual read with the grade-1 amplitudes at
        // zero measures the grade-1 truncation, not the system.
        if (jacrec) {
            const double q2 = std::sqrt(2.0);
            const double w0 = t.W0;   // the layout parameter, not a point value
            // ⚠ ROUND 224: THREE OF THE FIVE FORMS CARRY n, AND THE SHOOTING
            // MOVES n.  Re-deriving throat_wrho.py's STEP 1/STEP 2 with n
            // symbolic (the recursion is rho dR/drho = R W / n, so n is in it
            // from the start) gives
            //     u1 = sqrt2 w0 / 4                       <- n-INDEPENDENT
            //     P1 = -sqrt2 n w0 / (6n - 3 sqrt2)
            //     b1 = 3 w0 (-6 sqrt2 n^4 + 22 n^3 - 15 sqrt2 n^2 + 9n - sqrt2)
            //             / (12 n^4 - 22 sqrt2 n^3 + 30 n^2 - 9 sqrt2 n + 2)
            // and all three reduce to round 176's recorded values at n = sqrt2
            // EXACTLY (checked symbolically).  The e_1 normalisation that makes
            // W's rho^1 coefficient exactly w0 is e1 = sqrt2 w0 / 2, which is
            // itself n-free -- that is why u1 has no n.
            // The effect is small: dP1/dn = w0/3 and db1/dn = 0 at n = sqrt2,
            // so over the shooting's |delta-n| ~ 1e-3 this is a 0.1% change in
            // P1 and a stationary b1.  Implemented because "re-evaluate the
            // seed at each n_k" means this, not because it is large.
            const double ne = nexp;
            const double u1 = q2 / 4.0 * w0;
            const double P1 = -q2 * ne * w0 / (6.0 * ne - 3.0 * q2);
            const double b1 = 3.0 * w0
                * (-6.0 * q2 * ne * ne * ne * ne + 22.0 * ne * ne * ne
                   - 15.0 * q2 * ne * ne + 9.0 * ne - q2)
                / (12.0 * ne * ne * ne * ne - 22.0 * q2 * ne * ne * ne
                   + 30.0 * ne * ne - 9.0 * q2 * ne + 2.0);
            matchv[NG + NT + 0]           = 2.0 * matchv[0] * u1;
            matchv[NG + NT + NCE]         = matchv[NCE] * P1;
            matchv[NG + NT + 3 * NCE]     = matchv[3 * NCE] * b1;
            if (physh) {
                // H_phys = H_seed r_m^-n; G <- G - H_phys r_m^n = G - H_seed.
                // Same order as rescale_h.py: H from the old G, then G.
                const double rmn = std::pow(rm, ne);
                const int fam[3] = {0, NCE, 3 * NCE};   // PS, PH, BR
                for (int f : fam) {
                    const double hs = matchv[NG + NT + f];
                    matchv[NG + NT + f] = hs / rmn;
                    matchv[f] -= hs;
                }
                emit("FJPJ_physical_h", 1.0);
                emit("FJPJ_physical_h_rmn", rmn);
                if (rank == 0)
                    std::cout << std::setprecision(17)
                              << "#  --physical-h: H x r_m^-n (r_m^n = " << rmn
                              << "), G <- G - H r_m^n:  G_PS = " << matchv[0]
                              << "  G_PH = " << matchv[NCE]
                              << "  G_BR = " << matchv[3 * NCE] << "\n";
            }
            emit("FJPJ_seed_grade1", 1.0);
            emit("FJPJ_seed_w0", w0);
            if (rank == 0)
                std::cout << std::setprecision(17)
                          << "# seed-grade1  w0 = " << w0 << "  nexp = " << ne
                          << "  H_PS = " << matchv[NG + NT]
                          << "  H_PH = " << matchv[NG + NT + NCE]
                          << "  H_BR = " << matchv[NG + NT + 3 * NCE] << "\n";
        }
        emit("FJPJ_seed_match", 1.0);
    }
    // ⚠ GENERIC AMPLITUDES -- A RANK INSTRUMENT, AND NOTHING ELSE.  The
    // reconstruction in throatth_eqs.hpp reads the AMPLITUDES, not the fields,
    // so --seed-perturb cannot reach it: it makes qbar nonzero as a field and
    // leaves S_QF and S_QB at exactly zero, which is the quantity the grade-1
    // block is linearised on.  A rank read wants generic data (the throat
    // rank scripts have used fixed seeds since round 77), and this fills every
    // G and H entry with a deterministic value of the requested size.  The
    // state is NOT physical and no residual from it means anything.
    if (jacmatch && ampgen != 0.0) {
        unsigned st = 4242u;
        for (std::size_t i = 0; i < matchv.size(); i++) {
            st = st * 1664525u + 1013904223u;
            const double u = double(st >> 8) / double(1u << 24) - 0.5;
            matchv[i] += ampgen * u;
        }
        emit("FJPJ_amp_generic", ampgen);
        if (rank == 0)
            std::cout << "#  --amp-generic " << ampgen
                      << ": every G and H amplitude perturbed; RANK ONLY\n";
    }
    std::vector<std::unique_ptr<Scalar>> mbase;
    auto mbname = [](const char* pre, int k) {
        char b[16]; std::snprintf(b, sizeof b, "%s%02d", pre, k);
        return std::string(b);
    };
    std::vector<std::string> mbnames;
    if (jacmatch) {
        // fill cos(2k th), cos((2k+1) th), sin(2k th) at the collocation
        // points and tag each with the basis it belongs to.  ⚠ std_base() is
        // COS_EVEN, std_anti_base() COS_ODD and std_anti_base(1) SIN_EVEN --
        // the same three calls the six fields' own declarations use, so the
        // profiles are in the SAME spaces the tau projection reads.
        // ⚠ ROUND 195: THE RADIAL FACTOR, restored.  A theta-only profile is the
        // grade-0 amplitude WITH ITS RADIAL FACTOR DROPPED, which is why dr
        // annihilated it and the C1 row collapsed to dr(F) = 0 (round 194).
        // The factors are read from scripts/throat_th2.py:66-71 -- not from
        // round 428's table, which lists the amplitudes without them:
        //
        //   psi2 = e^{2uh}/r        -> g0 = -1        qf = qh       -> g0 = 0
        //   Phb  = (Ph_/r) rho      -> g0 = n - 1     br = bh r     -> g0 = +1
        //   bt   = Bh rho           -> g0 = n         Qb = Qh       -> g0 = 0
        //
        // and they agree with round 188's INDEPENDENTLY MEASURED grade set
        // (-1, n-1, 0, 1, n, 0) off the assembly's own Ser objects.
        // Stage 1 fixes n = sqrt(2) exactly, per research round 487 ruling (3).
        //
        // ⚠ The profiles are per FIELD now, not per angular family, because the
        // radial factor differs between fields sharing a family.  The plain
        // COS_EVEN family MCE is kept as well, with no radial factor, because
        // --jac-match-break needs it as the wrong-family control (round 172).
        const double NEXP = nexp;
        struct Fam { const char* pre; int n; int kind; double g0; };
        // ⚠ SIX MORE SETS FOR --jac-recursion, and both kinds are needed.
        //   A**  the PURE ANGULAR profile of each family, no radial factor.
        //        The theta-ODE rows live at ONE radius, so a radial factor
        //        there is a constant folded into an unknown that already
        //        carries it.  ACE duplicates MQF and ACO duplicates MQB by
        //        value; they are separate names so a later change to a field's
        //        g0 cannot silently move the angular basis with it.
        //   N**  the GRADE-1 radial profile, r^{g0 + n}: one step of the
        //        rho = r^n series (throat_th2.py's Ser index), which is what
        //        lets C0 and C1 determine G and G_1 TOGETHER.
        const Fam fam[13] = { {"MPS", NCE, 0, -1.0},      {"MPH", NCE, 0, NEXP - 1.0},
                             {"MQF", NCE, 0,  0.0},      {"MBR", NCE, 0,  1.0},
                             {"MBT", NSE, 2,  NEXP},     {"MQB", NCO, 1,  0.0},
                             {"MCE", NCE, 0,  0.0},
                             {"ACE", NCE, 0,  0.0},      {"ASE", NSE, 2,  0.0},
                             {"ACO", NCO, 1,  0.0},
                             {"NPS", NCE, 0, NEXP - 1.0},
                             {"NPH", NCE, 0, 2.0 * NEXP - 1.0},
                             {"NQF", NCE, 0, NEXP} };
        const Fam fam2[3] = { {"NBR", NCE, 0, NEXP + 1.0},
                              {"NBT", NSE, 2, 2.0 * NEXP},
                              {"NQB", NCO, 1, NEXP} };
        std::vector<Fam> allfam(fam, fam + 13);
        allfam.insert(allfam.end(), fam2, fam2 + 3);
        for (const Fam& f : allfam)
            for (int j = 0; j < f.n; j++) {
                const int k = (f.kind == 2) ? j + 1 : j;
                auto sp = std::make_unique<Scalar>(space);
                for (int d = 0; d < ndom; d++) {
                    const Kadath::Domain* dm = space.get_domain(d);
                    Val_domain& v = sp->set_domain(d);
                    v.allocate_conf();
                    Index ix(dm->get_nbr_points());
                    do {
                        const double th = dm->get_coloc(2)(ix(1));
                        const double ang = (f.kind == 0) ? std::cos(2.0 * k * th)
                                         : (f.kind == 1) ? std::cos((2.0*k + 1.0) * th)
                                                         : std::sin(2.0 * k * th);
                        // ⚠ the compact domain carries r = infinity, where
                        // r^{+g0} is inf and r^{-|g0|} is 0.  The profiles are
                        // read ONLY at the inner face of domain 0, so the
                        // compact domain is filled with 0 rather than with an
                        // infinity that would propagate as a NaN.
                        const double rr = t.pts[d][ix(0)].r;
                        // ⚠ A ZERO-GRADE PROFILE IS FINITE AT r = infinity.
                        // The guard below exists because r^{g0} is inf or 0
                        // there; with g0 = 0 there is no radial factor at all,
                        // and zeroing it anyway makes the pure-angular A**
                        // families vanish in the compact domain -- which makes
                        // SPS zero and log(SPS) meaningless in exactly the
                        // domain the theta-ODE defs are also registered in.
                        const double rad = (f.g0 == 0.0) ? 1.0
                                         : ((!std::isfinite(rr)) ? 0.0
                                            : std::pow(rr, f.g0));
                        v.set(ix) = rad * ang;
                    } while (ix.inc());
                }
                if      (f.kind == 0) sp->std_base();
                else if (f.kind == 1) sp->std_anti_base();
                else                  sp->std_anti_base(1);
                // ⚠ NAMED BY j, NOT BY k.  k carries the SIN_EVEN offset for
                // the angular function only; the row loop indexes profiles by j
                // from 0 for every family.  The first version named by k and
                // registered MBT01 where the row asked for MBT00 -- "Unknown
                // operator MBT00" at parse time, which is the good failure: it
                // cannot assemble a wrong system, only refuse to assemble.
                mbnames.push_back(mbname(f.pre, j));
                mbase.push_back(std::move(sp));
            }
    }

    std::cout << "# building system" << std::endl;
    System_of_eqs syst(space, 0, dtop);
    std::cout << "# system built" << std::endl;
    // ⚠ THE BACKBONE'S OWN TAIL, kept as a CONSTANT so the outer row can
    // subtract it.  Research round 345: the row is not "Phb has no 1/r tail" but
    // "Phb's 1/r tail equals Phb_P's", because psi^2 = (R/r)e^{2 eps U} and
    // R -> r + M_P + ..., so R/r carries its own 1/r piece.  Writing the first
    // imposes a condition wrong by exactly the backbone's mass term -- and it
    // would assemble cleanly and solve a different problem.  PHP is filled from
    // the same W*R/r the seed uses, BEFORE any perturbation touches PH.
    // ⚠ PHP IS FILLED BEFORE ANY SCALING TOUCHES PH.  Ordering is the whole
    // point: if PHP were copied afterwards it would capture the scaled field
    // and the outer row's backbone subtraction would silently cancel whatever
    // the scaling did.  Round 137's first version did exactly that.
    Scalar PHP(space);
    for (int d = 0; d < ndom; d++) {
        Val_domain& v = PHP.set_domain(d);
        v.allocate_conf();
        Index ix(space.get_domain(d)->get_nbr_points());
        do { v.set(ix) = (d > dtop) ? 0.0 : PH(d)(ix); } while (ix.inc());
    }
    PHP.std_base();

    // ⚠ alpha_P IS W, AND THAT IS READ OFF THE SEED RATHER THAN ASSUMED.  The
    // seed above sets  vps = R/r  and  vph = W R/r, so Phb_P = alpha_P psi_P^2
    // gives alpha_P = W.  ALP is filled from t.pts[d][i].W directly -- the same
    // table the seed uses -- and BEFORE any perturbation or scaling, for the
    // reason PHP is: a reference captured after the perturbation is not a
    // reference (round 137).
    Scalar ALP(space);
    for (int d = 0; d < ndom; d++) {
        Val_domain& v = ALP.set_domain(d);
        v.allocate_conf();
        Index ix(space.get_domain(d)->get_nbr_points());
        do {
            v.set(ix) = (d > dtop) ? 1.0 : t.pts[d][ix(0)].W;
        } while (ix.inc());
    }
    ALP.std_base();

    // ⚠ THE EXPLICIT THROAT PROFILES, applied AFTER PHP is filled so the outer
    // row's backbone subtraction is unaffected, and after the seed so they ADD
    // to it rather than replace it.
    if (btamp != 0.0 || bramp != 0.0 || brB != 0.0) {
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            Val_domain& vb = BT.set_domain(d);
            Val_domain& vr = BR.set_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                const double rr = t.pts[d][ix(0)].r;
                const double tt = dm->get_coloc(2)(ix(1));
                if (!std::isfinite(rr))
                    continue;             // the compact domain's outermost node
                if (btamp != 0.0) {
                    double prof = std::pow(rr, btpow);
                    if (bttaper)
                        prof /= std::pow(1.0 + rr * rr, btpow);
                    vb.set(ix) += btamp * prof * std::sin(btang * tt) / 2.0;
                }
                if (bramp != 0.0 || brB != 0.0)
                    vr.set(ix) += std::pow(rr, brpow)
                                  * (bramp * std::sin(tt) * std::sin(tt)
                                     + brB / std::sqrt(2.0));
            } while (ix.inc());
        }
        emit("FJP_bt_prof_pow", btpow);
        emit("FJP_bt_prof_amp", btamp);
        emit("FJP_bt_prof_ang", btang);
        emit("FJP_bt_prof_taper", bttaper ? 1.0 : 0.0);
        emit("FJP_br_prof_pow", brpow);
        emit("FJP_br_prof_A", bramp);
        emit("FJP_br_prof_B", brB);
    }

    if (throat) {
        const double q2 = std::sqrt(2.0);
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            Val_domain& vp = PS.set_domain(d);
            Val_domain& vb = BT.set_domain(d);
            Val_domain& vr = BR.set_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                const double rr = t.pts[d][ix(0)].r;
                if (!std::isfinite(rr))
                    continue;
                const double tt = dm->get_coloc(2)(ix(1));
                const double s2 = std::sin(tt) * std::sin(tt);
                const double du = (1.0 / (2.0 * q2)) * tha0 * std::pow(rr, q2)
                                  * (thA * s2 + thD);
                const double amp = tha0 * thb0 * std::pow(rr, q2 + 1.0);
                vp.set(ix) *= std::exp(2.0 * du);
                vb.set(ix) += amp * thA * std::sin(tt) * std::cos(tt);
                vr.set(ix) += amp * (thA * s2 + thB / q2);
                if (thC != 0.0 || thE != 0.0) {
                    const double dvp = (1.0 / q2) * tha0 * thP0
                                       * std::pow(rr, 2.0 * q2 - 1.0)
                                       * (thC * s2 + thE);
                    PH.set_domain(d).set(ix) *= std::exp(dvp);
                }
            } while (ix.inc());
        }
        emit("FJP_throat_A", thA);
        emit("FJP_throat_B", thB);
        emit("FJP_throat_D", thD);
        emit("FJP_throat_a0", tha0);
        emit("FJP_throat_b0", thb0);
        emit("FJP_throat_C", thC);
        emit("FJP_throat_E", thE);
        emit("FJP_throat_P0", thP0);
    }

    if (qlog != 0.0) {
        for (int d = 0; d <= dtop; d++) {
            const Kadath::Domain* dm = space.get_domain(d);
            Val_domain& v = QF.set_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                const double rr = t.pts[d][ix(0)].r;
                if (std::isfinite(rr) && rr > 0.0)
                    v.set(ix) += qlog * std::log(rr);
            } while (ix.inc());
        }
        emit("FJP_qlog", qlog);
    }

    // the constant-family walk (round 137), AFTER PHP is safe
    if (scalePS != 1.0 || scalePH != 1.0 || scaleBR != 1.0) {
        for (int d = 0; d <= dtop; d++) {
            Val_domain& a = PS.set_domain(d);
            Val_domain& b = PH.set_domain(d);
            Val_domain& c = BR.set_domain(d);
            Index ix(space.get_domain(d)->get_nbr_points());
            do { a.set(ix) *= scalePS; b.set(ix) *= scalePH;
                 c.set(ix) *= scaleBR; } while (ix.inc());
        }
        PS.std_base(); PH.std_base(); BR.std_base();
    }
    if (outerpert != 0.0) {
        // a KNOWN 1/r perturbation on top of the backbone tail
        for (int d = 0; d <= dtop; d++) {
            Val_domain& v = PH.set_domain(d);
            Index ix(space.get_domain(d)->get_nbr_points());
            do {
                double rr = t.pts[d][ix(0)].r, den = 1.0;
                for (int k = 0; k < outerpow; k++) den *= rr;
                v.set(ix) += outerpert / den;
            } while (ix.inc());
        }
        PH.std_base();
    }

    // ⚠ THE SIX UNKNOWNS ARE CONSTANTS FOR EVERY DIAGNOSTIC AND VARIABLES FOR
    // THE JACOBIAN.  add_cst is what makes the residual diagnostics a pure
    // evaluation -- nothing is solved for, so nothing can be silently adjusted.
    // A Jacobian needs them to be unknowns, and that is the ONLY thing
    // --dump-jacobian changes about the registration; the def chain, the bases
    // and the read-back contract are identical either way.
    // ⚠ ONE SWITCH, TWO FLAGS.  --newton needs the same registration as
    // --dump-jacobian (fields as variables); nothing else about the run may
    // differ, or the system solved would not be the system measured.
    const bool jacon = !jacdump.empty() || donewton;
#ifdef TRUMPET_BULK2
    Scalar* pv2rem[3] = {nullptr, nullptr, nullptr};      // round 357: the remainder variables PU PF PB (--pv2)
    if (pv2on && (!jacon || !defstore.empty() || !defapply.empty() || !stageA.empty() || jacinner || jacouterfull)) {
        std::cerr << "FATAL: --pv2 runs as a Jacobian / Newton registration only, without --defect(-store), --stageA, "
                     "--jac-inner, --jac-outer-full\n";
        return 1;
    }
#endif
    if (!jacon) {
    // ⚠ DUMPED WHERE THE SYSTEM SEES THEM, not where they are first built.
    // The first version of this sat before PHP -- and so before the throat
    // profiles, before --qlog and before the gauge walk -- so it wrote the bare
    // seed whatever was asked for, and the log detector's selftest recovered
    // 0 from a planted 1.  That is the fourth member of round 154's family in
    // eight rounds, and the selftest is why it was found in one run.
    if (!fieldsout.empty() && rank == 0) {
        std::ofstream ff(fieldsout);
        ff << "# field values written by finiteJ_probe --dump-fields\n";
        ff << "fields PS PH QF BR BT QB\n";
        ff << std::setprecision(17);
        const Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
        for (int d = 0; d <= dtop; d++) {
            Index ix(space.get_domain(d)->get_nbr_points());
            do {
                ff << "val " << d << " " << ix(0) << " " << ix(1)
                   << " " << t.pts[d][ix(0)].r
                   << " " << space.get_domain(d)->get_coloc(2)(ix(1));
                for (int q = 0; q < 6; q++)
                    ff << " " << (*fp[q])(d)(ix);
                ff << "\n";
            } while (ix.inc());
        }
        std::cout << "# fields written to " << fieldsout << "\n";
    }

        syst.add_cst("PS", PS);
        syst.add_cst("PH", PH);
        syst.add_cst("QF", QF);
        syst.add_cst("BR", BR);
        syst.add_cst("BT", BT);
        syst.add_cst("QB", QB);
#ifdef TRUMPET_CHI_UNKNOWN
        // ⚠ BOTH BRANCHES.  A first version registered CH only in the
        // add_var branch, and the production invocation carries --clean, which
        // takes THIS one -- so CH was never registered, the emitted defs
        // referenced a name the system did not have, and registration
        // segfaulted.  CH is a VARIABLE here too: with the six fields as
        // constants the system is ECHI on CH alone, which is exactly the J = 0
        // control this build exists to run.
        syst.add_var("CH", CH);
        if (rank == 0)
            std::cout << "#  --chi-unknown: CH registered as a VARIABLE"
                         " (--clean branch; the six fields are csts here)\n";
#endif
    } else {
        auto wanted = [](const std::string& list, const char* nm) {
            if (list == "all") return true;
            return (',' + list + ',').find(std::string(",") + nm + ",")
                   != std::string::npos;
        };
        const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
        Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 357 (research round 703): --pv2, the PUNCTURE formulation's unknowns.  psi^2 = psi2_P e^{2u}, Phibar = Phibar_P
        // e^{phi}, beta^r = beta^r_P + B^r (beta^theta, q, Qbar are their own remainders): the variables PU, PF, PB replace PS, PH,
        // BR (same positions, same bases), SEEDED from the full-field seed at every node -- u = (1/2) ln(PS / psi2_P), phi =
        // ln(PH / Phibar_P), B^r = BR - b0 -- with the backbone from the --pv2-coeffs table (the same values PV<name> carries).
        // PS PH BR stay C++ Scalars holding the seed (gate P0b compares the reconstructions with them); the system never sees them.
        static Scalar PU(space), PF(space), PB(space);
        if (pv2on) {
            if (pv2coeffs.empty()) { std::cerr << "FATAL: --pv2 needs --pv2-coeffs\n"; return 1; }
            std::ifstream fin(pv2coeffs);
            std::string line, w;
            std::getline(fin, line);
            std::istringstream h2(line);
            std::vector<std::string> tok;
            while (h2 >> w) tok.push_back(w);
            auto it = std::find(tok.begin(), tok.end(), "r");
            std::vector<std::string> nms(it + 1, tok.end());
            auto col = [&](const char* nm) {
                auto f = std::find(nms.begin(), nms.end(), nm);
                if (f == nms.end()) throw std::runtime_error(std::string("--pv2: the coefficient table lacks ") + nm);
                return static_cast<int>(f - nms.begin());
            };
            const int cP = col("psi2P"), cH = col("PhbP"), cB = col("b0");
            std::map<std::pair<int, int>, std::array<double, 3>> bk;
            while (std::getline(fin, line)) {
                std::istringstream ls(line);
                int d = 0, i = 0; std::string rs;
                ls >> d >> i >> rs;
                std::vector<double> v;
                std::string tkn;
                while (ls >> tkn) v.push_back(tkn == "inf" ? std::nan("") : std::stod(tkn));
                bk[{d, i}] = {v.at(cP), v.at(cH), v.at(cB)};
            }
            double bad = 0;
            for (int d = 0; d < ndom; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                for (Scalar* sp : {&PU, &PF, &PB}) sp->set_domain(d).allocate_conf();
                Index ix(dm->get_nbr_points());
                do {
                    auto f = bk.find({d, ix(0)});
                    if (f == bk.end()) { std::cerr << "FATAL: --pv2: no coefficient row for " << d << " " << ix(0) << "\n"; return 1; }
                    const double u = 0.5 * std::log(PS(d)(ix) / f->second[0]), ph = std::log(PH(d)(ix) / f->second[1]),
                                 b = BR(d)(ix) - f->second[2];
                    if (!std::isfinite(u) || !std::isfinite(ph) || !std::isfinite(b)) bad++;
                    PU.set_domain(d).set(ix) = u;
                    PF.set_domain(d).set(ix) = ph;
                    PB.set_domain(d).set(ix) = b;
                } while (ix.inc());
            }
            if (bad) { std::cerr << "FATAL: --pv2: " << bad << " non-finite remainder seed values\n"; return 1; }
            PU.std_base(); PF.std_base(); PB.std_base();
            // ⚠ ROUND 358 (gate E0): --pv2-state FILE, the six unknowns set to POLYNOMIAL states, exactly representable:
            // lines "F d i j a" -> F = sum a T_i(xi) Th_j(theta) in domain d (xi the domain's numerical radial coordinate;
            // Th_j = cos 2j th for PU PF PB QF, sin 2(j+1) th for BT, cos (2j+1) th for QB); a line "F d decay m" multiplies
            // domain d's F by (1 - xi)^m (vanishing at r = inf in the compactified domain)
            if (!pv2state.empty()) {
                std::map<std::string, Scalar*> tgt = {{"PU", &PU}, {"PF", &PF}, {"PB", &PB}, {"QF", &QF}, {"BT", &BT}, {"QB", &QB}};
                std::map<std::string, std::map<int, std::vector<std::array<double, 3>>>> cf;
                std::map<std::string, std::map<int, int>> dec;
                std::map<std::tuple<std::string, int, int, int>, double> nodal;   // round 359: "N F d i j v" node values (added)
                std::ifstream fs(pv2state);
                std::string F, w2;
                int d = 0;
                while (fs >> F) {
                    if (F == "N") {
                        std::string G; int dd, i, j; double v;
                        fs >> G >> dd >> i >> j >> v;
                        nodal[std::make_tuple(G, dd, i, j)] = v;
                        continue;
                    }
                    if (!(fs >> d >> w2)) break;
                    if (w2 == "decay") { int m; fs >> m; dec[F][d] = m; continue; }
                    int j; double a; fs >> j >> a;
                    cf[F][d].push_back({static_cast<double>(std::stoi(w2)), static_cast<double>(j), a});
                }
                for (auto& T : tgt) {
                    Scalar& S = *T.second;
                    for (int dd = 0; dd < ndom; dd++) {
                        const Kadath::Domain* dm = space.get_domain(dd);
                        S.set_domain(dd).allocate_conf();
                        Index ix(dm->get_nbr_points());
                        do {
                            const double xi = dm->get_coloc(1)(ix(0)), tt = dm->get_coloc(2)(ix(1));
                            double v = 0;
                            for (const auto& c : cf[T.first][dd]) {
                                const int i = static_cast<int>(c[0]), j = static_cast<int>(c[1]);
                                const double Ti = std::cos(i * std::acos(std::max(-1.0, std::min(1.0, xi))));
                                const double Th = T.first == "BT" ? std::sin(2.0 * (j + 1) * tt)
                                                : T.first == "QB" ? std::cos((2.0 * j + 1) * tt) : std::cos(2.0 * j * tt);
                                v += c[2] * Ti * Th;
                            }
                            if (dec[T.first].count(dd)) v *= std::pow(1.0 - xi, dec[T.first][dd]);
                            auto nf = nodal.find(std::make_tuple(T.first, dd, static_cast<int>(ix(0)), static_cast<int>(ix(1))));
                            if (nf != nodal.end()) v += nf->second;
                            S.set_domain(dd).set(ix) = v;
                        } while (ix.inc());
                    }
                }
                PU.std_base(); PF.std_base(); PB.std_base(); QF.std_base();
                BT.std_anti_base(1);
                QB.std_anti_base();
                if (rank == 0) std::cout << "#  --pv2-state: the six unknowns set from " << pv2state << "\n";
            }
            fn[0] = "PU"; fn[1] = "PF"; fn[3] = "PB";
            pv2rem[0] = &PU; pv2rem[1] = &PF; pv2rem[2] = &PB;
            fp[0] = &PU; fp[1] = &PF; fp[3] = &PB;
            if (rank == 0)
                std::cout << "#  --pv2: unknowns PU PF QF PB BT QB (remainders u, phi, q~, B^r, B^theta, Qbar), seeded from the "
                             "full-field seed minus the backbone at every node\n";
        }
        // ⚠ ROUND 360 (research round 718, P2 read 1): --ff-state FILE, the full-field system's fields perturbed at nodes (no --pv2)
        if (!ffstate.empty()) {
            if (pv2on) { std::cerr << "FATAL: --ff-state is the full-field control (no --pv2)\n"; return 1; }
            std::map<std::string, Scalar*> tgt = {{"PS", &PS}, {"PH", &PH}, {"QF", &QF}, {"BR", &BR}, {"BT", &BT}, {"QB", &QB}};
            std::ifstream fs(ffstate);
            std::string kind, F;
            int d, i, j, nl = 0;
            double v;
            while (fs >> kind >> F >> d >> i >> j >> v) {
                Index ix(space.get_domain(d)->get_nbr_points());
                ix.set(0) = i; ix.set(1) = j;
                const double old = (*tgt.at(F))(d)(ix);
                tgt.at(F)->set_domain(d).set(ix) = kind == "M" ? old * (1.0 + v) : (kind == "S" ? v : old + v);   // S: set
                nl++;
            }
            if (rank == 0) std::cout << "#  --ff-state: " << nl << " node perturbations of the full fields from " << ffstate << "\n";
        }
#endif
        for (int q = 0; q < 6; q++) {
            if (wanted(jacfields, fn[q])) syst.add_var(fn[q], *fp[q]);
            else                          syst.add_cst(fn[q], *fp[q]);
        }
#ifdef TRUMPET_CHI_UNKNOWN
        // ⚠ CH is ALWAYS a variable, and deliberately not subject to
        // --jac-fields.  Its defining equation ECHI is registered for every
        // domain by the bulk loop, so making it a constant would leave ECHI as
        // a condition on nothing -- an over-determined system that reports a
        // residual instead of an error.  Round 236's rule.
        syst.add_var("CH", CH);
        if (rank == 0)
            std::cout << "#  --chi-unknown: CH registered as a VARIABLE"
                         " (COS_EVEN, std_base); ECHI comes from the emission's"
                         " own equation list\n";
#endif
    }
    syst.add_cst("RR", RR);
    syst.add_cst("ST", ST);
    syst.add_cst("CT", CT);
    syst.add_cst("C2", C2);
    syst.add_cst("H2", H2);
    syst.add_cst("L2", L2);
    syst.add_cst("CX", CX);
    syst.add_cst("SQ", SQ);
    syst.add_cst("T7", T7);
    // `ones` is a field the apps register themselves (BH2d/NS2d do the same);
    // the emitted monomials materialise against it.
    syst.add_cst("ones", ONE);
#ifdef TRUMPET_BULK2
    // ⚠ ROUND 342: --stageA FILE (scripts/stageA_throat.py --write): the J = 0 throat closure's columns.  Each column c
    // is ONE scalar unknown TAcc; its value (d = 0) and r-derivative (d = 1) at r_m, per field, on the field's own
    // padded angular functions (PS PH QF BR cos 2k th, BT sin 2k th, QB cos (2k+1) th) enter as r-independent PROFILE
    // constants Z<d><F><cc>.  The seed is subtracted (ZS<F>, a copy of the field at registration): at J = 0 the seed is
    // the backbone, which the throat carries with every amplitude 0.  STATIC: add_cst keeps a reference.
    static std::vector<std::unique_ptr<Scalar>> sacst;
    static std::unique_ptr<SBShared> sbshared;
    static std::unique_ptr<sbh::HZShared> hzshared;     // round 347: --horizon-live
    sbh::Ope_kbphi* kbphi = nullptr;                    // round 347: --komar-betaphi (owned by the Komar Eq_int)
    std::map<std::string, std::vector<int>> saprof;     // "<d><F>" -> the columns with a profile there
    int sancol = 0;
    int komar_row = -1;                                 // round 348: the Komar row's Eq_int index (= its residual row)
    if (!stageA.empty()) {
        std::ifstream fin(stageA);
        if (!fin) {
            std::cerr << "FATAL: --stageA: cannot read " << stageA << "\n";
            return 1;
        }
        std::map<std::string, std::map<int, double>> zv;  // "<d><F><cc>" -> k -> value
        std::map<std::string, int> nsec;
        std::string ln;
        int nz = 0;
        while (std::getline(fin, ln)) {
            std::istringstream is(ln);
            std::string tag;
            if (!(is >> tag) || tag[0] == '#') continue;
            if (tag == "col") {
                int c; std::string sec;
                is >> c >> sec;
                if (c != sancol) { std::cerr << "FATAL: --stageA: columns out of order at " << c << "\n"; return 1; }
                sancol++;
                nsec[sec]++;
            } else if (tag == "z") {
                int c, d, k; std::string F; double v;
                is >> c >> F >> d >> k >> v;
                if (c >= sancol || (d != 0 && d != 1) || k < 0) { std::cerr << "FATAL: --stageA: bad line " << ln << "\n"; return 1; }
                char b[24]; std::snprintf(b, sizeof b, "%d%s%02d", d, F.c_str(), c);
                zv[b][k] = v;
                nz++;
            } else {
                std::cerr << "FATAL: --stageA: unknown tag " << tag << "\n";
                return 1;
            }
        }
        const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
        Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
        for (int q = 0; q < 6; q++) {
            sacst.push_back(std::make_unique<Scalar>(*fp[q]));
            syst.add_cst((std::string("ZS") + fn[q]).c_str(), *sacst.back());
        }
        for (const auto& e : zv) {
            const std::string key = e.first;
            const std::string F = key.substr(1, 2);
            const int kind = (F == "BT") ? 2 : (F == "QB") ? 1 : 0;
            auto sp = std::make_unique<Scalar>(space);
            for (int d = 0; d < ndom; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                Val_domain& v = sp->set_domain(d);
                v.allocate_conf();
                Index ix(dm->get_nbr_points());
                do {
                    const double th = dm->get_coloc(2)(ix(1));
                    double a = 0.0;
                    for (const auto& kv : e.second)
                        a += kv.second * ((kind == 0) ? std::cos(2.0 * kv.first * th)
                                        : (kind == 1) ? std::cos((2.0 * kv.first + 1.0) * th)
                                                      : std::sin(2.0 * kv.first * th));
                    v.set(ix) = a;
                } while (ix.inc());
            }
            if      (kind == 0) sp->std_base();
            else if (kind == 1) sp->std_anti_base();
            else                sp->std_anti_base(1);
            sacst.push_back(std::move(sp));
            syst.add_cst(("Z" + key).c_str(), *sacst.back());
            saprof[key.substr(0, 3)].push_back(std::stoi(key.substr(3)));
        }
        emit("FJPJ_stageA_cols", sancol);
        if (rank == 0) {
            std::cout << "#  --stageA: " << sancol << " throat columns from " << stageA << " (";
            for (const auto& ns : nsec) std::cout << ns.first << " " << ns.second << " ";
            std::cout << "), " << zv.size() << " profiles (" << nz << " coefficients), seed copies ZSPS..ZSQB\n";
        }
    }
    // ⚠ --amax-table: one weight field per equation, W(r) on domain 0 (Chebyshev series in domain 0's ln r, from
    // scripts/python_bulk.py --write-amax), 1 in every other domain.  STATIC: add_cst keeps a reference.
    static std::vector<std::unique_ptr<Scalar>> amaxw;
    std::map<std::string, bool> amaxhas;
    if (!amaxtable.empty()) {
        std::ifstream fin(amaxtable);
        std::string tag;
        double lo = 0, hi = 0;
        int deg = 0;
        fin >> tag >> lo >> hi >> deg;
        if (!fin || tag != "domain0") {
            std::cerr << "FATAL: --amax-table " << amaxtable << " unreadable\n";
            return 1;
        }
        std::string nm;
        while (fin >> nm) {
            std::vector<double> co(deg + 1);
            for (int q = 0; q <= deg; q++) fin >> co[q];
            amaxw.emplace_back(new Scalar(space));
            Scalar& W = *amaxw.back();
            double wmin = 1e300, wmax = -1e300;
            for (int d = 0; d < ndom; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                Val_domain& vw = W.set_domain(d);
                vw.allocate_conf();
                Index idx(dm->get_nbr_points());
                do {
                    double w = 1.0;
                    if (d == 0) {
                        const double rr = dm->get_radius()(idx);
                        const double x = 2.0 * std::log(rr / lo) / std::log(hi / lo) - 1.0;
                        double b1 = 0, b2 = 0;              // Clenshaw
                        for (int q = deg; q >= 1; q--) { const double t = 2 * x * b1 - b2 + co[q]; b2 = b1; b1 = t; }
                        w = x * b1 - b2 + co[0];
                        wmin = std::min(wmin, w); wmax = std::max(wmax, w);
                    }
                    vw.set(idx) = w;
                } while (idx.inc());
            }
            W.std_base();
            syst.add_cst(("W" + nm).c_str(), W);
            amaxhas[nm] = true;
            if (rank == 0)
                std::cout << "#  --amax-table: W" << nm << " registered, domain 0 range " << wmin << " .. " << wmax
                          << " (1 elsewhere)\n";
        }
    }
    // ⚠ PUNCTURE V2 (research rounds 701-702, phase 2a, gate P0): --pv2-coeffs FILE, the backbone as precomputed
    // coefficients (scripts/pv2_coeffs.py: one row per domain and radial collocation index, "dom i r c1 c2 ..."), each
    // registered as a constant field PV<name> (add_cst; never differentiated), equal on every theta node.  The
    // compactified domain's r = inf row is 'inf' in the file (R diverges there): stored as 0, a placeholder the
    // emitted equations' domain-2 scaling must not read.  --pv2-dump FILE writes back every PV<name> at every
    // collocation point AS THE PARSER EVALUATES IT (give_ope -> action -> value), for the gate.
    static std::vector<std::unique_ptr<Scalar>> pv2c;
    std::vector<std::string> pv2names;
    if (!pv2coeffs.empty()) {
        std::ifstream fin(pv2coeffs);
        std::string line;
        std::getline(fin, line);
        std::string w;
        {
            std::istringstream h2(line);
            std::vector<std::string> tok;
            while (h2 >> w) tok.push_back(w);
            auto it = std::find(tok.begin(), tok.end(), "r");
            if (it == tok.end()) { std::cerr << "FATAL: --pv2-coeffs header lacks 'r'\n"; return 1; }
            pv2names.assign(it + 1, tok.end());
        }
        std::map<std::pair<int, int>, std::vector<double>> rowv;
        while (std::getline(fin, line)) {
            std::istringstream ls(line);
            int d = 0, i = 0;
            std::string rs;
            ls >> d >> i >> rs;
            std::vector<double> v;
            for (size_t k = 0; k < pv2names.size(); k++) {
                std::string tkn;
                ls >> tkn;
                v.push_back(tkn == "inf" ? 0.0 : std::stod(tkn));
            }
            rowv[{d, i}] = v;
        }
        for (size_t k = 0; k < pv2names.size(); k++) {
            pv2c.emplace_back(new Scalar(space));
            Scalar& S = *pv2c.back();
            for (int d = 0; d < ndom; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                Val_domain& vs = S.set_domain(d);
                vs.allocate_conf();
                Index idx(dm->get_nbr_points());
                do {
                    auto f = rowv.find({d, idx(0)});
                    if (f == rowv.end()) {
                        std::cerr << "FATAL: --pv2-coeffs: no row for domain " << d << " radial index " << idx(0) << "\n";
                        return 1;
                    }
                    vs.set(idx) = f->second[k];
                } while (idx.inc());
            }
            S.std_base();
            syst.add_cst(("PV" + pv2names[k]).c_str(), S);
        }
        if (rank == 0)
            std::cout << "#  --pv2-coeffs: " << pv2names.size() << " backbone coefficients PV<name> registered from " << pv2coeffs
                      << " (" << rowv.size() << " radial rows)\n";
        if (!pv2dump.empty() && rank == 0) {
            std::ofstream fo(pv2dump);
            fo << std::setprecision(17) << "# dom i j r name value (as the parser evaluates PV<name>)\n";
            for (size_t k = 0; k < pv2names.size(); k++) {
                for (int d = 0; d < ndom; d++) {
                    char nrm[Kadath::LMAX];
                    Kadath::trim_spaces(nrm, ("PV" + pv2names[k]).c_str());
                    const Kadath::Term_eq T = syst.give_ope(d, nrm)->action();
                    const Kadath::Val_domain& v = sbh::vd(T.get_val_t(), d);
                    const Kadath::Domain* dm = space.get_domain(d);
                    Index idx(dm->get_nbr_points());
                    do {
                        fo << d << " " << idx(0) << " " << idx(1) << " " << dm->get_radius()(idx) << " " << pv2names[k] << " "
                           << v(idx) << "\n";
                    } while (idx.inc());
                }
            }
            std::cout << "#  --pv2-dump: -> " << pv2dump << "\n";
        }
    }
    // ⚠ ROUND 357 (research round 703): the puncture formulation's FULL-FIELD RECONSTRUCTIONS, Kadath definitions in every
    // domain the system covers, read ONLY by the consumers (the stage-B matching rows at r_m, the horizon rows and the Komar
    // row in domain 1, Komar's beta^phi term in domain 2) -- never by a bulk equation (those are in the remainders):
    //     RPS = PVpsi2P exp(2 PU),   RPH = PVPhbP exp(PF),   RBR = PVb0 + PB;   beta^theta, q~, Qbar are BT, QF, QB.
    // The consumers' six-name lists become {RPS, RPH, QF, RBR, BT, QB} (pv2fn); the inter-domain matching and the outer rows
    // act on the remainders themselves.  The expm1 operator is registered as `expmone` for the emitted remainder equations.
    static Kadath::Param pv2par;
    const char* pv2fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
    if (pv2on) {
        syst.add_ope("expmone", &pv2::expm1_action, &pv2par);
        const char* rd[3] = {"RPS = PVpsi2P * exp(2 * PU)", "RPH = PVPhbP * exp(PF)", "RBR = PVb0 + PB"};
        for (int d = 0; d <= dtop; d++)
            for (const char* x : rd) {
                syst.add_def(d, x);
                const std::string nm(x, std::string(x).find(' '));
                const Kadath::Val_domain& kv = syst.give_val_def_scalar_domain(nm.c_str(), d);
                Kadath::Index kix(space.get_domain(d)->get_nbr_points());
                (void)kv(kix);                           // the read-state contract (round 108)
            }
        pv2fn[0] = "RPS"; pv2fn[1] = "RPH"; pv2fn[3] = "RBR";
        for (int q = 0; q < 6; q++) sbh::FNAME[q] = pv2fn[q];          // the live horizon rows and Komar's beta^phi term
        if (rank == 0)
            std::cout << "#  --pv2: reconstructions RPS RPH RBR defined in domains 0.." << dtop
                      << "; consumers read RPS RPH QF RBR BT QB; expmone registered\n";
        // ⚠ GATE P0b, part 1: the reconstructions at the seed against the seed's own fields (value, dr, dt), every node
        if (!pv2p0b.empty()) {
            const Scalar* sf[3] = {&PS, &PH, &BR};
            const char* rn[3] = {"RPS", "RPH", "RBR"};
            std::ostringstream os;
            os << std::setprecision(3);
            double worst = 0;
            for (int q = 0; q < 3; q++)
                for (int k = 0; k < 3; k++) {
                    double e = 0, sc = 0;
                    for (int d = 0; d <= dtop; d++) {
                        const std::string ex = k == 0 ? std::string(rn[q]) : (k == 1 ? "dr(" : "dt(") + std::string(rn[q]) + ")";
                        char nrm[Kadath::LMAX];
                        Kadath::trim_spaces(nrm, ex.c_str());
                        const Kadath::Term_eq T = syst.give_ope(d, nrm)->action();
                        const Kadath::Val_domain& v = sbh::vd(T.get_val_t(), d);
                        const Scalar ref = k == 0 ? Scalar(*sf[q]) : (k == 1 ? Scalar(sf[q]->der_r()) : Scalar(sf[q]->der_var(2)));
                        Index ix(space.get_domain(d)->get_nbr_points());
                        double ed = 0, sd = 0;
                        do {
                            const double rv = space.get_domain(d)->get_radius()(ix);
                            if (k == 1 && !std::isfinite(rv)) continue;          // dr at r = inf: not a point value
                            ed = std::max(ed, std::fabs(v(ix) - ref(d)(ix)));
                            sd = std::max(sd, std::fabs(ref(d)(ix)));
                        } while (ix.inc());
                        os << "  " << rn[q] << " " << (k == 0 ? "value" : k == 1 ? "dr   " : "dt   ") << " domain " << d
                           << ": max |recon - seed| " << ed << "  (max |seed| " << sd << ", relative " << (sd > 0 ? ed / sd : ed) << ")\n";
                        e = std::max(e, sd > 0 ? ed / sd : ed);
                        sc = std::max(sc, sd);
                    }
                    worst = std::max(worst, e);
                }
            if (rank == 0) {
                std::ofstream fo(pv2p0b);
                fo << os.str() << "  worst relative " << worst << "\n";
                std::cout << os.str() << "#  --pv2-p0b: reconstructions vs seed, worst relative " << worst << " -> " << pv2p0b << "\n";
            }
            emit("FJPV_p0b_recon_worst", worst);
        }
    }
#endif
    syst.add_cst("PHP", PHP);
    syst.add_cst("ALP", ALP);
    syst.add_cst("DEL", sdefdelta);
    syst.add_cst("LAM", jacmixlam);
    // ⚠ JJ MUST MATCH THE DATA.  This was hardcoded to 0.0 -- correct for the
    // J = 0 seed, and silently wrong for manufactured data, which is generated
    // at J = 0.1.  Round 126 measured the consequence: D0022 = 6*JJ*sin^3, a def
    // containing NO field at all, disagreed with its twin by its entire value,
    // and that is what a constant mismatch looks like rather than a defect.
    // Round 125 read the whole effect as the emitted text and the twin
    // computing different functions; it was this.
    // ⚠ --jj WINS over the manufactured file's J, and the two are never mixed
    // silently: whichever is used is emitted as FJP_JJ.
    syst.add_cst("JJ", havejj ? jjoverride
                              : (mandata.empty() ? 0.0 : man_J));
    // ⚠ n IS A CONSTANT OF THE SYSTEM, not just a C++ double.  The theta-ODE
    // rows carry the throat exponent explicitly -- every grade is a power of
    // r^n and the recursion relations are n-dependent -- so it has to be a
    // name the parser knows.  Registered beside JJ and from the same nexp the
    // seed-match and the Fam table use, so one --nexp moves all three.
    syst.add_cst("nexp", nexp);
    emit("FJP_JJ", havejj ? jjoverride
                          : (mandata.empty() ? 0.0 : man_J));
    if (rank == 0 && !mandata.empty())
        std::cout << "#   JJ set from the manufactured data: " << man_J << "\n";
    if (tailout) {
        // ⚠ REGISTERED HERE, with the csts, so the defs exist before any
        // equation is parsed -- the same ordering rule the matching profiles
        // follow (round 172: the parser resolves names at add_eq time).
        syst.add_def("TAILPS = multr(PS)");
        syst.add_def("TAILPH = multr(PH)");
        syst.add_def("TAILPHP = multr(PHP)");
        syst.add_def("TAILQF = multr(QF)");
        if (rank == 0) std::cout << "#  --tail-readout: 4 defs registered\n";
    }
    std::cout << "# csts registered" << std::endl;

    // ---- SMOKE: do the operators work at all, and where is the size limit? --
    // Two separate questions, and a 2254-character def failing answers neither
    // on its own.  Small defs with EXACT known answers first.
    if (!clean) {
        struct Sm { const char* def; const char* what; };
        const std::vector<Sm> sm = {
            {"S1 = dr(RR)", "dr(r) = 1"},
            {"S2 = (ST)^2 + (CT)^2", "sin^2 + cos^2 = 1"},
            {"S3 = dt(CT) + ST", "dt(cos) + sin = 0"},
            {"S4 = dt(ST) - CT", "dt(sin) - cos = 0"},
            {"S5 = dt(dt(CT)) + CT", "ddt(cos) + cos = 0"},
            {"S6 = dt(dt(C2)) + 4 * C2", "ddt(cos2th) + 4cos2th = 0  <- IS representable"},
            {"S7 = dt(C2)", "dt(cos2th) = -2 sin2th, max |.| = 2"},
            // ---- THE VOCABULARY BATTERY: which constructs are usable? ----
            {"V1 = divsint(multsint(C2)) - C2", "divsint . multsint = id"},
            {"V2 = divr(multr(C2)) - C2",       "divr . multr = id"},
            {"V3 = lap2(H2)",                   "lap2(r^2 cos2th) = 0 EXACT"},
            {"V4 = lap(L2)",                    "lap(r^2 P_2) = 0 EXACT"},
            {"V5 = multr(divr(C2)) - C2",       "multr . divr = id"},
            {"V6 = lap2(C2) * (RR)^2 + 4 * C2", "lap2(cos2th) = -4cos2th/r^2"},
            // ---- cot(theta) WITHOUT a cos(theta) field.  There is no
            // Ope_mult_cost, but d_th(sin X) = cos X + sin d_th X gives
            //     cot(theta) X = divsint(dt(multsint(X))) - dt(X)
            // in operators that have just been verified individually.
            {"V7 = divsint(dt(multsint(SQ))) - dt(SQ) - T7", "cot(th)*sin^2 = sin2th/2, built"},
            {"V8 = divrsint(multrsint(C2)) - C2", "divrsint . multrsint = id"},
            // ---- cos(theta) * X WITHOUT a division, and so without the axis
            // precondition the cot construction carries.  From
            //     d_th(sin X) = cos X + sin d_th X
            //     =>  cos(theta) X == dt(multsint(X)) - multsint(dt(X))
            // Distribution (round 317) makes monomials combine, so a term can
            // acquire cos with no matching 1/sin, and this is the only way to
            // emit that in a vocabulary with no Ope_mult_cost.
            //
            // ⚠ It is NOT checked against the CT field: round 103 measured that
            // cos(theta) is outside the scalar COS_EVEN span, so CT holds an
            // alias and the comparison would be against garbage.  The check is
            // pointwise against a value computed here, below.
            {"V9 = dt(multsint(ones)) - multsint(dt(ones))", "cos(th) * 1, built"},
            {"V10 = dt(multsint(C2)) - multsint(dt(C2))", "cos(th) * cos2th, built"},
            // ---- research round 297 ruling (3): measure the add_cst exposure
            // rather than argue it.  PS is theta-INDEPENDENT in the seed, the
            // same shape as L0ModelT's 39 coefficient fields.
            {"S8 = dt(PS)", "dt of a theta-independent add_cst field = 0"},
            {"S9 = dt(dt(PS))", "ddt of the same = 0"},
            // ---- T8 bisection: with BT = 0 and BR theta-independent, only
            // these survive.  Each is compared with sympy at the probe point.
            {"P1 = dr(dr(BR))",                   "P1"},
            {"P2 = divr(divr(multr(dr(BR))))",    "P2 = dr(BR)/r"},
            {"P3 = divr(divr(multr(divr(BR))))",  "P3 = BR/r^2"},
            {"P4 = divr(dr(BR))",                 "P4 = dr(BR)/r"},
            {"P5 = divr(divr(BR))",               "P5 = BR/r^2"},
            {"P6 = multr(divr(BR)) - BR",         "P6 = 0"},
            {"P7 = divr(multr(BR)) - BR",         "P7 = 0"},
            // the T8 terms that MUST vanish on this seed (BT = 0, BR theta-indep)
            {"Q1 = dt(dt(BR) + (-1 * (multr(BT))))",   "Q1 = 0"},
            {"Q2 = multr(dt(BT) + divr(BR)) - BR",     "Q2 = 0"},
            {"Q3 = dr(BT) + divr(divr(dt(BR) + (-1 * (multr(BT)))))", "Q3 = Lrt = 0"},
            {"Q4 = divsint(BT)",                       "Q4 = divsint of a zero field"},
            {"Q5 = divsint(dt(multsint(BT))) - dt(BT)", "Q5 = cot(BT) = 0"},
            {"Q6 = dt(BR)",                            "Q6 = 0"},
            {"Q7 = multr(BT)",                         "Q7 = 0"},
            // A1's inner terms, one at a time
            {"Z1 = (-1 * (-1 * (multr(dr(BR))))) - multr(dr(BR))", "Z1 = 0?"},
            {"Z2 = multr(dr(BR))",                     "Z2 = r dr(BR)"},
            {"Z3 = multr(dt(BT) + divr(BR))",          "Z3 = BR"},
            {"Z4 = dt(dt(BR) + (-1 * (multr(BT)))) + ((-1 * (-1 * (multr(dr(BR))))) + (-1 * (multr(dt(BT) + divr(BR)))))", "Z4 = A1 inner"},
            {"Z6 = (-1 * (-1 * (multr(dr(BR))))) + (-1 * (multr(dt(BT) + divr(BR))))", "Z6 = Z2 - Z3"},
            {"Z7 = dt(BR) + BR - BR",   "Z7 = dt(BR) = 0, added to a COS_EVEN field"},
            {"Z8 = dt(BR) + multr(dr(BR)) - multr(dr(BR))", "Z8 = 0, mixing dt into a sum"},
            {"Z9 = dt(PS) + PS - PS",   "Z9 = 0, same with a nonzero smooth field"},
            {"Y1 = (-1 * (multr(dt(BT) + divr(BR)))) + multr(dt(BT) + divr(BR))", "Y1: -1*(op(a+b))"},
            {"Y2 = (0 - (multr(dt(BT) + divr(BR)))) + multr(dt(BT) + divr(BR))", "Y2: 0-(op(a+b))"},
            {"Y3 = ((-1) * (multr(dt(BT) + divr(BR)))) + multr(dt(BT) + divr(BR))", "Y3: (-1)*(op(a+b))"},
            {"Y4 = (-1 * (multr(divr(BR)))) + multr(divr(BR))", "Y4: -1*(op(simple))"},
            {"Y5 = (-1 * (dt(BT) + divr(BR))) + (dt(BT) + divr(BR))", "Y5: -1*(a+b) no op"},
            {"Z10 = Z2 - Z3",  "Z10: the SAME sum via NAMED sub-defs"},
            // ⚠ log inside an expression: each operand right, difference wrong
            {"L1 = dr(log(PS)) - dr(log(PS))",   "L1 = 0?"},
            {"L2 = log(PS) - log(PS)",           "L2 = 0?"},
            {"L3 = dr(log(PH)) - dr(log(PH))",   "L3 = 0?"},
            {"L4 = dr(log(PH)) - 4 * dr(log(PS))", "L4 = the T8 combination inline"},
            {"L5 = log(PS) * PS - log(PS) * PS", "L5 = 0?"},
            {"Z11 = (-1 * (-1 * (multr(dr(BR))))) + (-1 * Z3)", "Z11: one named"},
            {"Z5 = divr(divr(dt(dt(BR) + (-1 * (multr(BT)))) + ((-1 * (-1 * (multr(dr(BR))))) + (-1 * (multr(dt(BT) + divr(BR)))))))", "Z5 = A1 second term"},
            // ---- which EXPRESSION SHAPES does the parser accept? ----
        };
        for (const auto& x : sm) {
            try {
                syst.add_def(x.def);
            } catch (const std::exception& ex) {
                std::cout << "#   " << x.what << " : add_def THREW " << ex.what()
                          << std::endl;
                continue;
            }
            const char* nm = std::string(x.def).substr(0, 2).c_str();
            char id[3] = {x.def[0], x.def[1], 0};
            double mx = 0.0;
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v = syst.give_val_def_scalar_domain(id, d);
                Index ix(space.get_domain(d)->get_nbr_points());
                do { mx = std::max(mx, std::fabs(v(ix))); } while (ix.inc());
            }
            double want = 0.0;
            if (std::string(id) == "S1" || std::string(id) == "S2") want = 1.0;
            if (std::string(id) == "S7") want = 2.0;
            emit(std::string("FJP_smoke_") + id, std::fabs(mx - want));
            std::cout << "#   " << x.what << "  ->  |value - expected| = "
                      << std::setprecision(3) << std::fabs(mx - want) << std::endl;
            (void)nm;
        }
    }
    // ---- the built cos(theta)*X against a value computed HERE ------------
    if (!clean) {
        double w9 = 0.0, w10 = 0.0;
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& a = syst.give_val_def_scalar_domain("V9", d);
            const Val_domain& b = syst.give_val_def_scalar_domain("V10", d);
            const Kadath::Domain* dm = space.get_domain(d);
            Index ix(dm->get_nbr_points());
            do {
                const double th = dm->get_coloc(2)(ix(1));
                w9 = std::max(w9, std::fabs(a(ix) - std::cos(th)));
                w10 = std::max(w10,
                               std::fabs(b(ix) - std::cos(th) * std::cos(2 * th)));
            } while (ix.inc());
        }
        emit("FJP_multcost_ones", w9);
        emit("FJP_multcost_cos2th", w10);
        if (rank == 0)
            std::cout << "#   cos(th)*X built from dt/multsint, vs cos(th)*X "
                         "computed here:  X=1 " << w9 << "   X=cos2th " << w10
                      << "\n";
    }

    // ---- how long a def can the parser take?  Built from ONE repeated term,
    // so only the length varies.
    if (!clean) {
        std::string acc = "PS";
        for (int k = 1; k <= 120; k++) {   // ~145 is where it dies, and NOT reproducibly
            acc = "(" + acc + " + PS)";
            if (k < 100 || k % 5) continue;
            const std::string d = "L" + std::to_string(k) + " = " + acc;
            std::cout << "#   parser length probe: " << acc.size()
                      << " chars, depth " << k << std::endl << std::flush;
            syst.add_def(d.c_str());
        }
    }

    (void)monolithic;
    // ---- THE ACCEPTANCE TEST.  finiteJ_register() owns the read-state
    // contract -- it registers each def and reads it into configuration space,
    // which is what the evaluator needs and what the probe must not be trusted
    // to remember.  The emission is NOT registered by hand here.
    //
    // ⚠ finiteJ_detail::subdefs() is reached only by the bisection flags below,
    // which break the contract on purpose.
    const auto& SUB = Trumpet::finiteJ_detail::subdefs();
    const int nsub = (maxdefs < 0) ? int(SUB.size())
                                   : std::min<int>(maxdefs, int(SUB.size()));
    emit("FJP_axis_violations",
         static_cast<double>(Trumpet::finiteJ_axis_violations().size()));
    // ⚠ the list holds every mixed sum the ordering pass CONSIDERED, and says
    // of each whether it was swapped or left; counting the list as "reordered"
    // would claim more than it shows.
    {
        int nswap = 0;
        for (const char* o : Trumpet::finiteJ_ordered_sums()) {
            if (std::string(o).find("swapped") != std::string::npos)
                nswap++;
            if (rank == 0)
                std::cout << "#   sum ordering (seed-specific): " << o << "\n";
        }
        emit("FJP_ordered_sums_considered",
             static_cast<double>(Trumpet::finiteJ_ordered_sums().size()));
        emit("FJP_ordered_sums_swapped", static_cast<double>(nswap));
    }
    if (rank == 0)
        for (const char* v : Trumpet::finiteJ_axis_violations())
            std::cout << "#   axis violation carried by the emission: " << v
                      << "\n";
    try {
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 357: --pv2 registers NO full-field bulk (its def chain reads PS PH BR, which are not system names there);
        // the puncture formulation's remainder equations take its place (the emitter, research round 704)
        if (pv2on) {
            if (rank == 0) std::cout << "#  --pv2: the full-field bulk def chain is NOT registered\n";
        } else
#endif
        if (maxdefs < 0) {
            Trumpet::finiteJ_register(syst, space, 0, dtop, !breakcontract);
        } else {
            // --maxdefs truncates the emission, so the header's registration
            // cannot be used; this path is a diagnostic and says so.
            for (int si = 0; si < nsub; si++) {
                syst.add_def((std::string(SUB[si].name) + " = " + SUB[si].def)
                                 .c_str());
                if (touch)
                    Trumpet::finiteJ_detail::read_def(syst, space, SUB[si].name,
                                                      0, dtop);
            }
        }
    } catch (const std::exception& ex) {
        if (rank == 0)
            std::cerr << "FATAL: registration threw: " << ex.what() << "\n";
        MPI_Finalize();
        return 3;
    }
    emit("FJP_subdefs", static_cast<double>(nsub));

    // ---- STEP 4, FIRST PIECE: S_def and its two self-checks ---------------
    // ⚠ EVERY PIECE IS ITS OWN NAMED DEF, so no sum has an unnamed first
    // operand (round 108's defect) and every operand is read in registration
    // order by add_def.  The expression is transcribed from
    // working_draft.tex l.1996-2003 term by term rather than simplified first.
    //
    // ⚠ ONE TERM IS OMITTED AND THE OMISSION IS MEASURED, NOT ASSUMED.
    // D ln(r sin th) . D X = (1/r) dr(X) + (cot th / r^2) dt(X), and the second
    // piece is dropped here because alpha_P is a function of r alone so
    // dt(ln alpha_P) = 0.  That is exactly the kind of claim this project has
    // been wrong about, so FJP_sdef_dtLA reports max |dt(LA)| over the grid and
    // the block REFUSES if it is not zero.  Emitting the cot form instead would
    // put a divsint on an operand of sin-order 0 into a clean emission, which
    // is what rounds 126 and 144 cost.
    if (sdef) {
        const char* SD[] = {
            "LA = log(ALP)",
            "LPH = log(PHP)",
            "DLA = dr(LA)",
            "DLP = dr(LPH)",
            "TLA = dt(LA)",
            "TLP = dt(LPH)",
            "SA = lap(LA)",
            "SB1 = DLP * DLA",
            "SB2 = TLP * TLA",
            "SB3 = divr(divr(SB2))",
            "SB4 = SB1 + SB3",
            "SB = 2 * SB4",
            "SC = divr(DLA)",
            "SG1 = DLA * DLA",
            "SG2 = TLA * TLA",
            "SG3 = divr(divr(SG2))",
            "SG = SG1 + SG3",
            "SS1 = SA + SB",
            "SS2 = SS1 + SC",
            "SS3 = DEL * SS2",
            "SG4 = DEL * SG",
            "SG5 = DEL * SG4",
            "SDEF = SS3 + SG5",
            "RSD = SDEF * RR",
            "RRSD = RSD * RR",
        };
        for (const char* d : SD)
            syst.add_def(d);
        // ⚠ FETCHING IS NOT READING (round 108): index every def once, in
        // registration order, before anything is read back.
        for (const char* d : SD) {
            std::string nm(d);
            nm = nm.substr(0, nm.find(' '));
            for (int dd = 0; dd <= dtop; dd++) {
                const Val_domain& v =
                    syst.give_val_def_scalar_domain(nm.c_str(), dd);
                Index ix(space.get_domain(dd)->get_nbr_points());
                do { (void) v(ix); } while (ix.inc());
            }
        }
        // ⚠ std::max SILENTLY SWALLOWS NaN, so a sup-norm built from it cannot
        // detect a non-finite field: std::max(m, NaN) returns m, because every
        // comparison with NaN is false.  The first version of this guard used
        // exactly that and reported max |S_def| = 0.295 on a layout whose
        // values were NaN at every point it had skipped.  The non-finite points
        // are COUNTED separately, which is the only way the check can fail.
        long nonfin = 0;
        auto sup = [&](const char* nm, int dd) {
            const Val_domain& v = syst.give_val_def_scalar_domain(nm, dd);
            double m = 0.0;
            Index ix(space.get_domain(dd)->get_nbr_points());
            do {
                const double x = v(ix);
                if (!std::isfinite(x)) { nonfin++; continue; }
                m = std::max(m, std::fabs(x));
            } while (ix.inc());
            return m;
        };
        double dtla = 0.0, dtlp = 0.0, sd = 0.0;
        for (int dd = 0; dd <= dtop; dd++) {
            dtla = std::max(dtla, sup("TLA", dd));
            dtlp = std::max(dtlp, sup("TLP", dd));
            sd = std::max(sd, sup("SDEF", dd));
        }
        emit("FJP_sdef_nonfinite", static_cast<double>(nonfin));
        emit("FJP_sdef_delta", sdefdelta);
        emit("FJP_sdef_dtLA", dtla);
        emit("FJP_sdef_dtLPH", dtlp);
        emit("FJP_sdef_sup", sd);
        if (rank == 0) {
            std::cout << "#\n#   S_def, delta = " << sdefdelta << "\n";
            std::cout << "#   max |dt(ln alpha_P)| = " << dtla
                      << "   max |dt(ln Phb_P)| = " << dtlp
                      << "   (the omitted cot term is proportional to the "
                         "first)\n";
            std::cout << "#   max |S_def| = " << sd << "\n";
        }
        // ⚠ S_def GOES AS 1/r^2 AT THE THROAT (draft l.2007-2009), so a layout
        // whose inner domain REACHES r = 0 cannot carry it: ln alpha_P = ln 0
        // there and every derived quantity is non-finite.  Measured on
        // backbone_stock_res21.dat, whose first radius is exactly 0.  Refused
        // rather than reported, because a table of nan reads as a failed build
        // and this is a statement about the layout.
        if (nonfin || !std::isfinite(sd)) {
            if (rank == 0)
                std::cerr << "FATAL: S_def is not finite at " << nonfin
                          << " point(s) on this layout.  It goes as 1/r^2 at "
                             "the throat, so an inner domain reaching r = 0 "
                             "cannot carry it.\n";
            MPI_Finalize();
            return 7;
        }
        if (dtla != 0.0) {
            if (rank == 0)
                std::cerr << "FATAL: dt(ln alpha_P) is not identically zero, so "
                             "the omitted cot(theta) term is not zero either "
                             "and S_def as built is incomplete\n";
            MPI_Finalize();
            return 6;
        }
        // SELF-CHECK 2: near the throat S_def -> 2 delta (delta + 2) / r^2,
        // draft l.2007-2009.  Reported as r^2 S_def against that constant, at
        // the innermost radii of domain 0, WITH its approach rather than as a
        // single number: ln alpha_P = sqrt2 ln r + O(1) is a leading-order
        // statement and the O(1) is what the approach measures.
        if (rank == 0) {
            const double want = 2.0 * sdefdelta * (sdefdelta + 2.0);
            std::cout << "#   near-throat check: r^2 S_def -> 2 d (d+2) = "
                      << want << "\n";
            std::cout << "#     i   r            r^2 S_def        ratio\n";
            const Val_domain& v =
                syst.give_val_def_scalar_domain("RRSD", 0);
            Index ix(space.get_domain(0)->get_nbr_points());
            const int npr = space.get_domain(0)->get_nbr_points()(0);
            for (int i = 0; i < std::min(6, npr); i++) {
                Index jx(space.get_domain(0)->get_nbr_points());
                jx.set(0) = i; jx.set(1) = 0;
                std::cout << "#     " << std::setw(3) << i << "   "
                          << std::setw(11) << t.pts[0][i].r << "   "
                          << std::setw(14) << v(jx) << "   "
                          << (want != 0.0 ? v(jx) / want : 0.0) << "\n";
            }
            emit("FJP_sdef_throat_target", want);
            Index jx(space.get_domain(0)->get_nbr_points());
            jx.set(0) = 0; jx.set(1) = 0;
            emit("FJP_sdef_r2S_innermost", v(jx));
        }
    }

    // ---- --dump-jacobian: the BULK operator, with NO boundary rows ---------
    // ⚠ WHAT THIS IS AND IS NOT.  These are the six equations registered as
    // equations on every domain and nothing else: no inner match to the
    // rho-series, no outer far-field rows, no compatibility at R = 2M.  So it
    // is NOT P2 and must never be quoted as one -- P2 is a left-null quantity
    // of the FULL BVP and research round 341 is explicit that sigma_min, a
    // right-null quantity, does not answer the blocker question either.
    //
    // What it establishes is one-sided and worth having: adding rows cannot
    // decrease sigma_min, so sigma_min(bulk + BC) >= sigma_min(bulk).  And the
    // counting m - n is reported beside it, because if the bulk is square its
    // left null space is empty and it contributes no obstruction at all, which
    // would put the whole compatibility question in the BC rows.
    if (!basisprobe.empty() && (!jacon || !clean)) {
        // ⚠ The plant destroys the physical fields, so every other output of
        // this run is meaningless.  Refuse rather than let a planted run be
        // mistaken for a real one -- there is no reading of a residual here
        // that would look wrong.
        if (rank == 0)
            std::cerr << "FATAL: --basis-probe requires --clean and "
                         "--dump-jacobian; the fields are planted and nothing "
                         "else this run produces is meaningful.\n";
        MPI_Finalize();
        return 13;
    }
    if (jacon && jacmatch && jacouterfull) {
        // ⚠ The incidence check locates the inner block as the LAST 12nt - 6
        // rows, which is true only because --jac-inner is registered last.
        // --jac-outer-full appends after it, so the two together would make the
        // check report on the wrong rows while still returning a clean number.
        if (rank == 0)
            std::cerr << "FATAL: --jac-match and --jac-outer-full together; the "
                         "inner block would no longer be the last 12nt - 6 rows "
                         "and the incidence check would silently move.\n";
        MPI_Finalize();
        return 12;
    }
    if (jacon && jacmatch && !jacinner) {
        // ⚠ REFUSE rather than register.  The matching unknowns enter the C0/C1
        // rows and nothing else, so without --jac-inner they would be columns
        // no row touches -- the kernel would come back 8nt - 6 and would be
        // reporting this flag combination rather than the system.
        if (rank == 0)
            std::cerr << "FATAL: --jac-match requires --jac-inner; without the "
                         "C0/C1 rows the matching unknowns are unconstrained "
                         "columns and the nullity would measure the flags.\n";
        MPI_Finalize();
        return 11;
    }
    if (jacon) {
        // ---- --jac-match: registration, BEFORE any equation is parsed ------
        // ⚠ ORDER IS LOAD-BEARING.  The parser resolves names at add_eq time,
        // so both the profiles and the unknowns have to exist first.  And the
        // column block they occupy is Kadath's own: do_col_J walks variable
        // domains, then the nvar_double scalars in registration order, then
        // the fields -- so the matching unknowns are columns [0, 8nt-6).
        int match_ncol_before = 0, match_ncol_after = 0;
        if (jacmatch) {
            for (std::size_t i = 0; i < mbase.size(); i++)
                syst.add_cst(mbnames[i].c_str(), *mbase[i]);
            match_ncol_before = syst.get_nbr_unknowns();
            char nm[16];
            for (int g = 0; g < NG; g++) {
                std::snprintf(nm, sizeof nm, "G%02d", g);
                syst.add_var(nm, matchv[g]);
            }
            if (!jacmatchnotower)
                for (int tt = 0; tt < NT; tt++) {
                    std::snprintf(nm, sizeof nm, "T%02d", tt);
                    syst.add_var(nm, matchv[NG + tt]);
                }
            // ⚠ THE GRADE-1 BLOCK, registered AFTER the tower so the column
            // layout of every build without --jac-recursion is untouched.
            if (jacrec)
                for (int g = 0; g < NG; g++) {
                    std::snprintf(nm, sizeof nm, "H%02d", g);
                    syst.add_var(nm, matchv[NG + NT + g]);
                }
            // ⚠ STATIC, because add_var stores a POINTER and this must outlive
            // `syst` exactly as matchv does.  One scalar: the balance's own
            // constant, i.e. n's shooting residual.
            if (jacbalance && jacrec) {
                static double sbal_storage = 0.0;
                sbal_storage = 0.0;
                syst.add_var("SBAL", sbal_storage);
                sbal_ptr = &sbal_storage;
            }
            // ⚠ STATIC, as sbal_storage is.  u2's nt COS_EVEN coefficients,
            // registered right after SBAL, so they sit at columns
            // [2ng + 1, 2ng + 1 + nt), ahead of every field column.
            if (g2u2 && jacrec) {
                static std::vector<double> u2_storage;
                u2_storage.assign(ntheta, 0.0);
                // the J = 0 closed form u2 = -5 W^2/24 with W = G_PH/G_PS,
                // on the (physical-h) seed's grade-0 amplitudes
                const double Wg = matchv[NCE] / matchv[0];
                u2_storage[0] = -5.0 * Wg * Wg / 24.0;
                char un[16];
                for (int q = 0; q < ntheta; q++) {
                    std::snprintf(un, sizeof un, "UU%02d", q);
                    syst.add_var(un, u2_storage[q]);
                }
                emit("FJPJ_grade2u2_cols", ntheta);
                emit("FJPJ_grade2u2_seed", u2_storage[0]);
                if (rank == 0)
                    std::cout << std::setprecision(17)
                              << "#  --grade2-u2: " << ntheta << " unknowns UU00..UU"
                              << ntheta - 1 << " registered after SBAL; seed u2 mode 0"
                                 " = -5 W^2/24 = " << u2_storage[0]
                              << " (W = G_PH/G_PS = " << Wg << ")\n";
            }
            // ⚠ STATIC, as sbal_storage is: add_var keeps a pointer and these
            // must outlive `syst`.
            if (droptephi && jacrec) {
                static std::vector<double> wp_storage;
                wp_storage.assign(ntheta, 0.0);
                char wn[16];
                for (int q = 1; q < ntheta; q++) {
                    std::snprintf(wn, sizeof wn, "WP%02d", q);
                    syst.add_var(wn, wp_storage[q]);
                }
                if (rank == 0)
                    std::cout << "#  --drop-tephi: " << ntheta - 1
                              << " free coefficients WP01..WP"
                              << ntheta - 1 << " for TEPHI's ell >= 2\n";
            }
            match_ncol_after = syst.get_nbr_unknowns();
            emit("FJPJ_match_unknowns", match_ncol_after - match_ncol_before);
            emit("FJPJ_match_grade0", NG);
            emit("FJPJ_match_grade1", jacrec ? NG : 0);
            emit("FJPJ_match_tower", jacmatchnotower ? 0 : NT);
            emit("FJPJ_match_notower", jacmatchnotower ? 1.0 : 0.0);
        }
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 342: the stage-A throat amplitudes, one scalar per column, registered BEFORE any equation is parsed
        // (columns [0, ncol) of Kadath's layout).  STATIC: add_var stores a pointer.
        if (!stageA.empty()) {
            static std::vector<double> sata;
            sata.assign(sancol, 0.0);
            char nm[16];
            for (int c = 0; c < sancol; c++) {
                std::snprintf(nm, sizeof nm, "TA%02d", c);
                syst.add_var(nm, sata[c]);
            }
        }
        // ⚠ ROUND 345: the stage-B unknowns, one scalar each (STATIC: add_var stores a pointer), seeded from the data
        if (!stageB.empty()) {
            sbshared.reset(new SBShared(stageB, havejj ? jjoverride : 0.0));
            g_sbshared_timers = sbshared.get();           // round 419: TRUMPET_TIMERS
            g_sb_timer_print = [](const void* p, int it) {
                const SBShared* h = static_cast<const SBShared*>(p);
                std::cout << "#  timers lsq step " << it << " (rank 0, cumulative): throat values " << h->nval << " calls " << h->tv
                          << " s, throat Jacobian " << h->njac << " calls " << h->tj << " s\n";
            };
            g_lsq_rm = sbshared->ev.RM;                     // round 403: r_m for --stageB-lsq-w scalefree
#ifdef TRUMPET_STAGEB_MELLIN
            g_sb_pre = []() { sbshared->sync(); };          // M4d: the values at the Kadath scalars' current point (collective)
            g_sb_prejac = []() { sbshared->sync(); sbshared->ev.precompute_jacobian(sbshared->u); };
#endif
            static std::vector<double> sbu;
            sbu.resize(sbshared->ev.NU);
            char nm[16];
            if (!stageBxform.empty()) sbshared->read_xform(stageBxform);
            const std::vector<double> sbs = sbshared->kadath_seed();
            std::vector<double> sbd(sbshared->ev.NU, 0.0);
            if (!pv2sbdelta.empty()) {          // ⚠ ROUND 359 (gate P2): an offset on the scalars (y), e.g. eps M^-1 du along a direction
                std::ifstream fd(pv2sbdelta);
                for (double& v : sbd) if (!(fd >> v)) { std::cerr << "FATAL: --pv2-sbdelta: needs " << sbshared->ev.NU << " values\n"; return 1; }
                if (rank == 0) std::cout << "#  --pv2-sbdelta: stage-B scalar seeds offset from " << pv2sbdelta << "\n";
            }
            for (int q = 0; q < sbshared->ev.NU; q++) {
                sbu[q] = sbs[q] + sbd[q];
                std::snprintf(nm, sizeof nm, "SB%03d", q);
                syst.add_var(nm, sbu[q]);
            }
            sbshared->bind(&syst, 0);
            for (int q = 0; q < sbshared->ev.NU; q++)
                if (sbshared->terms[q]->get_val_d() != sbu[q] && pv2sbdelta.empty()) {
                    std::cerr << "FATAL: --stageB: scalar unknown " << q << " is not where it was registered\n";
                    return 1;
                }
            emit("FJPJ_stageB_unknowns", sbshared->ev.NU);
            if (rank == 0)
                std::cout << "#  --stageB: " << sbshared->ev.NU << " scalar unknowns SB000.. (J = " << sbshared->Jv
                          << "), data " << stageB << "\n";
        }
        // ⚠ ROUND 347: the defect correction's data (store: written as the system is registered; apply: read here)
        static DefectData dfd;
        static std::ofstream dfs;
        if (!defstore.empty() && !defapply.empty()) {
            std::cerr << "FATAL: --defect-store and --defect are alternatives\n";
            return 1;
        }
        if (!defstore.empty() && (havejj ? jjoverride : 0.0) != 0.0) {
            std::cerr << "FATAL: --defect-store stores F(x_seed; 0): run it at --jj 0\n";
            return 1;
        }
        if (!defstore.empty() && rank == 0) { dfs.open(defstore); dfs << std::setprecision(17); }
        if (!defapply.empty()) dfd.read(defapply);
        const bool dfon = !defstore.empty() || dfd.ok;
        auto dvals = [&](const Kadath::Val_domain& v, int d) {
            std::vector<double> out;
            Index ix(space.get_domain(d)->get_nbr_points());
            do out.push_back(v(ix)); while (ix.inc());
            return out;
        };
        auto dwrite = [&](const char* tag, const std::string& nm, int d, const std::vector<double>& v) {
            if (rank != 0) return;
            dfs << tag << ' ' << nm << ' ' << d << ' ' << v.size();
            for (double x : v) dfs << ' ' << x;
            dfs << '\n';
        };
        auto dfind = [&](const std::string& key) -> const std::vector<double>& {
            auto it = dfd.fld.find(key);
            if (it == dfd.fld.end()) throw std::runtime_error("--defect: no stored values for " + key);
            return it->second;
        };
        auto dfill = [&](Kadath::Val_domain& v, int d, const std::vector<double>& vals) {
            v.allocate_conf();                        // the configuration array (a fetched def may hold coefficients only)
            Index ix(space.get_domain(d)->get_nbr_points());
            std::size_t a = 0;
            do v.set(ix) = vals.at(a++); while (ix.inc());
            if (a != vals.size()) throw std::runtime_error("--defect: stored point count differs");
        };
        // the seed's own values of every field and its dr, in every domain: DCI<F>, DCID<F> (interfaces and outer rows)
        if (dfon) {
            const char* fnd[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
            for (const char* F : fnd) {
                Scalar SI(space), SD(space);
                SI.annule_hard();
                SD.annule_hard();
                for (int d = 0; d <= dtop; d++) {
                    const std::string vi = std::string("DCIV") + F, vd = std::string("DCIW") + F;
                    syst.add_def(d, (vi + " = " + F).c_str());
                    syst.add_def(d, (vd + " = dr(" + F + ")").c_str());
                    const Kadath::Val_domain& a = syst.give_val_def_scalar_domain(vi.c_str(), d);
                    const Kadath::Val_domain& b = syst.give_val_def_scalar_domain(vd.c_str(), d);
                    if (!defstore.empty()) {
                        dwrite("I", F, d, dvals(a, d));
                        dwrite("D", F, d, dvals(b, d));
                    } else {
                        (void)dvals(a, d);                    // FETCHING IS NOT READING (round 108): force the value
                        (void)dvals(b, d);
                        Kadath::Val_domain va(a), vb(b);
                        dfill(va, d, dfind(std::string("I ") + F + " " + std::to_string(d)));
                        dfill(vb, d, dfind(std::string("D ") + F + " " + std::to_string(d)));
                        SI.set_domain(d) = va;
                        SD.set_domain(d) = vb;
                    }
                }
                if (dfd.ok) {
                    syst.add_cst((std::string("DCI") + F).c_str(), SI);
                    syst.add_cst((std::string("DCID") + F).c_str(), SD);
                }
            }
            if (rank == 0)
                std::cout << "#  --defect" << (dfd.ok ? " (apply " + defapply : "-store (" + defstore)
                          << "): the seed's F and dr(F) in every domain (DCI<F>, DCID<F>)\n";
        }
#endif
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 358 (research rounds 704, 708): --pv2-eqs FILE, the remainder equations (scripts/pv2_emit.py, option (b)).
        // Pointwise constants PXS = sin th (SIN_ODD), PXC = cos th (COS_ODD), PXR = r, PXU = 1/r (both 0 at r = inf; PXR is
        // never read in domain 2), then per group the emitted defs (each READ after registration: round 108's contract), then
        // the six rows under the production's names and registration wrappers (EQFN sin^2-weighted, ESHT multsint under
        // --esht-nt2, domain 0 x W<eq> under --amax-table).
        static std::vector<std::unique_ptr<Scalar>> pv2px;
        std::vector<std::pair<std::vector<int>, std::vector<std::pair<std::string, std::string>>>> pv2grp;   // domains, eqs
        std::vector<std::vector<std::pair<std::string, std::string>>> pv2gdefs;
        if (!pv2eqs.empty()) {
            if (!pv2on) { std::cerr << "FATAL: --pv2-eqs needs --pv2\n"; return 1; }
            const char* pxn[4] = {"PXS", "PXC", "PXR", "PXU"};
            for (int k = 0; k < 4; k++) {
                pv2px.emplace_back(new Scalar(space));
                Scalar& X = *pv2px.back();
                for (int d = 0; d < ndom; d++) {
                    const Kadath::Domain* dm = space.get_domain(d);
                    X.set_domain(d).allocate_conf();
                    Index ix(dm->get_nbr_points());
                    do {
                        const double rr = dm->get_radius()(ix), tt = dm->get_coloc(2)(ix(1));
                        X.set_domain(d).set(ix) = k == 0 ? std::sin(tt) : k == 1 ? std::cos(tt)
                                                : k == 2 ? (std::isfinite(rr) ? rr : 0.0) : (std::isfinite(rr) ? 1.0 / rr : 0.0);
                    } while (ix.inc());
                }
                if (k == 0) X.std_base(1); else if (k == 1) X.std_anti_base(); else X.std_base();
                syst.add_cst(pxn[k], X);
            }
            std::ifstream fe(pv2eqs);
            std::string ln;
            while (std::getline(fe, ln)) {
                std::istringstream is(ln);
                std::string tag; is >> tag;
                if (tag == "G") {
                    std::string g; is >> g;
                    std::vector<int> dl; int d; while (is >> d) dl.push_back(d);
                    pv2grp.push_back({dl, {}});
                    pv2gdefs.emplace_back();
                } else if (tag == "D") {
                    std::string nm; is >> nm;
                    std::string tx; std::getline(is, tx);
                    pv2gdefs.back().emplace_back(nm, tx.substr(tx.find_first_not_of(' ')));
                } else if (tag == "E") {
                    std::string pn, nm; is >> pn >> nm;
                    pv2grp.back().second.emplace_back(pn, nm);
                }
            }
            int ndf = 0;
            const auto t_d0 = std::chrono::steady_clock::now();
            for (std::size_t g = 0; g < pv2grp.size(); g++)
                for (int d : pv2grp[g].first) {
                    if (d > dtop) continue;
                    for (const auto& df : pv2gdefs[g]) {
                        syst.add_def(d, (df.first + " = " + df.second).c_str());
                        const Kadath::Val_domain& kv = syst.give_val_def_scalar_domain(df.first.c_str(), d);
                        Kadath::Index kix(space.get_domain(d)->get_nbr_points());
                        (void)kv(kix);
                        ndf++;
                    }
                }
            const double tdf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count();
            int neq = 0;
            for (std::size_t g = 0; g < pv2grp.size(); g++)
                for (int d : pv2grp[g].first) {
                    if (d > dtop) continue;
                    for (const auto& e : pv2grp[g].second) {
                        std::string lhs = e.second;
                        if (e.first == "ESHT" && eshtnt2) lhs = "multsint(" + lhs + ")";
                        if (e.first == "EQFN" && eqfnsin2) lhs = "multsint(multsint(" + lhs + "))";
                        if (e.first == "EQFN" && eqfndrop) lhs = "multsint(" + lhs + ")";
                        if (d == 0 && amaxhas.count(e.first)) lhs = "W" + e.first + " * " + lhs;
                        syst.add_eq_inside(d, (lhs + " = 0").c_str());
                        neq++;
                        if (rank == 0 && (d == 0 || d == 2))
                            std::cout << "#  --pv2-eqs: domain " << d << " " << e.first << " registered as " << lhs << "\n";
                    }
                }
            emit("FJPV_eqs_defs", ndf);
            emit("FJPV_eqs_rows", neq);
            if (rank == 0)
                std::cout << "#  --pv2-eqs: " << ndf << " defs registered and read in " << tdf << " s; " << neq
                          << " equation registrations (add_eq_inside) from " << pv2eqs << "\n";
            // ⚠ GATE E0: every emitted def that is an ATOM or an equation, and the unknowns, at every node of each group
            if (!pv2e0.empty() && rank == 0) {
                std::ofstream fo(pv2e0);
                fo << std::setprecision(17);
                for (std::size_t g = 0; g < pv2grp.size(); g++) {
                    std::vector<std::string> nm = {"PU", "PF", "PB", "BT", "QF", "QB"};
                    for (const auto& df : pv2gdefs[g])
                        if (df.second.rfind("dr(", 0) == 0 || df.second.rfind("dt(", 0) == 0 || df.second.rfind("divsint(", 0) == 0
                            || df.second.rfind("multr(", 0) == 0)
                            nm.push_back(df.first);
                    for (const auto& e : pv2grp[g].second) nm.push_back(e.second);
                    for (int d : pv2grp[g].first) {
                        if (d > dtop) continue;
                        fo << "H " << d;
                        for (const auto& n : nm) fo << " " << n;
                        fo << "\n";
                        std::vector<const Kadath::Val_domain*> vv;
                        std::vector<std::unique_ptr<Kadath::Term_eq>> keep;
                        for (const auto& n : nm) {
                            char nrm[Kadath::LMAX];
                            Kadath::trim_spaces(nrm, n.c_str());
                            keep.emplace_back(new Kadath::Term_eq(syst.give_ope(d, nrm)->action()));
                            vv.push_back(&sbh::vd(keep.back()->get_val_t(), d));
                        }
                        const Kadath::Domain* dm = space.get_domain(d);
                        Index ix(dm->get_nbr_points());
                        do {
                            fo << "N " << d << " " << ix(0) << " " << ix(1) << " " << dm->get_coloc(1)(ix(0)) << " "
                               << dm->get_radius()(ix) << " " << dm->get_coloc(2)(ix(1));
                            for (const auto* v : vv) fo << " " << (*v)(ix);
                            fo << "\n";
                        } while (ix.inc());
                    }
                }
                std::cout << "#  --pv2-e0: -> " << pv2e0 << "\n";
            }
        }
#endif
#ifdef TRUMPET_BULK2
        if (!ffe0.empty() && rank == 0) {          // ⚠ ROUND 360: the full-field rows (their defs, by the production names) at every node
            std::ofstream fo(ffe0);
            fo << std::setprecision(17);
            for (int d = 0; d <= dtop; d++) {
                fo << "H " << d << " PS PH QF BR BT QB ESIG EQFN EPHI ESHR ESHT EQTW\n";
                std::vector<std::unique_ptr<Kadath::Term_eq>> keep;
                std::vector<const Kadath::Val_domain*> vv;
                for (const char* n : {"PS", "PH", "QF", "BR", "BT", "QB", "ESIG", "EQFN", "EPHI", "ESHR", "ESHT", "EQTW"}) {
                    char nrm[Kadath::LMAX];
                    Kadath::trim_spaces(nrm, n);
                    keep.emplace_back(new Kadath::Term_eq(syst.give_ope(d, nrm)->action()));
                    vv.push_back(&sbh::vd(keep.back()->get_val_t(), d));
                }
                const Kadath::Domain* dm = space.get_domain(d);
                Index ix(dm->get_nbr_points());
                do {
                    fo << "N " << d << " " << ix(0) << " " << ix(1) << " " << dm->get_coloc(1)(ix(0)) << " " << dm->get_radius()(ix)
                       << " " << dm->get_coloc(2)(ix(1));
                    for (const auto* v : vv) fo << " " << (*v)(ix);
                    fo << "\n";
                } while (ix.inc());
            }
            std::cout << "#  --ff-e0: -> " << ffe0 << "\n";
        }
#endif
        auto wanted_eq = [&](const char* nm) {
#ifdef TRUMPET_BULK2
            if (pv2on) return false;        // round 357: no full-field bulk row under --pv2
#endif
            if (jaceqs == "all") return true;
            return (',' + jaceqs + ',').find(std::string(",") + nm + ",")
                   != std::string::npos;
        };
        for (int d = 0; d <= dtop; d++)
            for (const char* ename : Trumpet::finiteJ_eq_names())
                if (wanted_eq(ename)) {
                    const bool proj = eshtnt2
                                      && std::string(ename) == "ESHT";
                    std::string lhs = proj
                        ? "multsint(" + std::string(ename) + ")"
                        : std::string(ename);
#ifdef TRUMPET_BULK2
                    // ⚠ ROUND 380 (research rounds 786-787): --recombine.  The shift-transport term S enters E_q as -2 w42 S, E_Phi/Phibar
                    // as +w42 S and E_sigma as +(1/2) w42 S (EPHI = Phibar x E_Phi/Phibar; EQFN, ESIG the assembly's E_q, E_sigma -- checked
                    // to 1e-12 against analysis_puncture's full() without twist), so these combinations carry no S: an exact, invertible
                    // recombination with constant coefficients.  Applied to the EXPRESSION, inside every existing wrapper (sin^2, W<eq>).
                    if (!recomb.empty() && (std::string(ename) == "EQFN" || std::string(ename) == "EPHI")) {
                        if (recomb != "786" && recomb != "787") {
                            std::cerr << "FATAL: --recombine takes 786 or 787\n";
                            return 1;
                        }
                        // the parser takes a sum only as a DEF's right-hand side (as the emission's defs), not as a row operator:
                        // register it as a def in this domain (read after registration -- round 108's contract), row = the def
                        const bool isq = std::string(ename) == "EQFN";
                        const std::string nm = isq ? "RCQ" : "RCP";
                        const std::string rhs = isq ? (recomb == "786" ? "(EQFN) + (4 * (ESIG))"
                                                                       : "((EQFN) + (3 * (ESIG))) + ((1 / 2) * ((EPHI) / (PH)))")
                                                    : "(EPHI) - ((2 * (PH)) * (ESIG))";
                        syst.add_def(d, (nm + " = " + rhs).c_str());
                        {
                            const Kadath::Val_domain& kv = syst.give_val_def_scalar_domain(nm.c_str(), d);
                            Kadath::Index kix(space.get_domain(d)->get_nbr_points());
                            (void)kv(kix);
                        }
                        lhs = nm;
                        if (d == 0 && rank == 0)
                            std::cout << "#  --recombine " << recomb << ": " << ename << " row = " << lhs << " = " << rhs << " (before its wrappers)\n";
                    }
                    if (eqfnsin2 && eqfndrop) {
                        std::cerr << "FATAL: --eqfn-sin2 and --eqfn-sin2-droptop are alternatives\n";
                        return 1;
                    }
                    if (eqfnsin2 && std::string(ename) == "EQFN") {
                        lhs = "multsint(multsint(" + lhs + "))";
                        if (d == 0 && rank == 0)
                            std::cout << "#  --eqfn-sin2: EQFN registered as " << lhs << " in every domain\n";
                    }
                    if (eqfnplain && std::string(ename) == "EQFN" && d == 0 && rank == 0)
                        std::cout << "#  --eqfn-plain: EQFN registered UNWEIGHTED in theta (" << lhs << ") in every domain (round 393)\n";
                    // ⚠ ROUND 337 (research round 666): multsint(multsint(EQFN))'s coefficient tau satisfies sum_k c_k = 0 (its
                    // value on the axis) at every radial index -- one exact dependency each (round 336).  Ruled: drop
                    // k = nt-1.  Kadath has no per-mode volume registration; multsint(EQFN) is SIN_ODD, whose tau keeps
                    // j = 0..nt-2, and since sin th sin(2j+1) th = (cos 2j th - cos(2j+2) th) / 2 its rows are an invertible
                    // (bidiagonal) recombination of c_0..c_{nt-2}: the SAME row space as the ruled drop (checked on the dumps).
                    if (eqfndrop && std::string(ename) == "EQFN") {
                        lhs = "multsint(" + lhs + ")";
                        if (d == 0 && rank == 0)
                            std::cout << "#  --eqfn-sin2-droptop: EQFN registered as " << lhs << " in every domain (SIN_ODD tau:"
                                         " nt-1 rows per radial index = sin^2 tests with k = nt-1 dropped)\n";
                    }
                    if (d == 0 && amaxhas.count(ename)) {
                        lhs = "W" + std::string(ename) + " * " + lhs;
                        if (rank == 0)
                            std::cout << "#  --amax-table: domain 0 " << ename << " registered as " << lhs << "\n";
                    }
#endif
                    // r^k, applied to the EXPRESSION and so before the tau
                    // projection.  k is read from --eq-prefactor NAME:k.
                    int kp = 0;
                    if (!eqpref.empty()) {
                        const std::string want = std::string(ename) + ":";
                        std::size_t at = (',' + eqpref).find(',' + want);
                        if (at != std::string::npos)
                            kp = std::atoi(eqpref.c_str()
                                           + (at + want.size()));
                    }
                    for (int t2 = 0; t2 < kp; t2++)
                        lhs = "multr(" + lhs + ")";
                    if (kp && d == 0 && rank == 0)
                        std::cout << "#  --eq-prefactor " << ename
                                  << " -> r^" << kp << "\n";
#ifdef TRUMPET_CHI_UNKNOWN
                    // ⚠⚠ ECHI IS ZEROTH ORDER AND MUST NOT BE TAU-PROJECTED.
                    // add_eq_inside is documented "assumed to be SECOND order"
                    // (system_of_eqs.hpp:845), and that is exactly why round 262
                    // came out 6*nt rows short: it discarded ECHI's top two
                    // radial coefficients per (domain, angular mode) as if they
                    // were a boundary freedom, when ECHI carries no derivative
                    // of CH at all and every collocation point is a condition.
                    //
                    // Research round 556 ruled "impose every radial coefficient
                    // via add_eq_mode".  add_eq_full IS that, and is the
                    // library's own primitive for it -- documented
                    // "an equation to be solved inside a domain (assumed to be
                    // zeroth order i.e. with no derivatives)"
                    // (system_of_eqs.hpp:1009) -- so it takes one call per
                    // domain instead of nr*nt add_eq_mode calls and cannot get
                    // the coefficient bookkeeping wrong.  The COUNT is the
                    // check, not this comment.
                    if (std::string(ename) == "ECHI") {
                        syst.add_eq_full(d, (lhs + " = 0").c_str());
                        if (d == 0 && rank == 0)
                            std::cout << "#  --chi-unknown: ECHI registered by"
                                         " add_eq_full (zeroth order, NO tau"
                                         " projection) in every domain\n";
                        continue;
                    }
#endif
#ifdef TRUMPET_BULK2
                    // ⚠ ROUND 347: the bulk row's defect, the seed's own values of the registered lhs (a def of the same text)
                    if (dfon) {
                        const std::string dn = std::string("DCV") + ename;
                        syst.add_def(d, (dn + " = " + lhs).c_str());
                        const Kadath::Val_domain& lv = syst.give_val_def_scalar_domain(dn.c_str(), d);
                        if (!defstore.empty()) {
                            dwrite("V", ename, d, dvals(lv, d));
                        } else {
                            (void)dvals(lv, d);               // force the value (and its basis) before the copy
                            Scalar S(space);
                            S.annule_hard();
                            Kadath::Val_domain vv(lv);
                            dfill(vv, d, dfind(std::string("V ") + ename + " " + std::to_string(d)));
                            S.set_domain(d) = vv;
                            const std::string cn = std::string("DQ") + ename + "x" + static_cast<char>('a' + d);
                            syst.add_cst(cn.c_str(), S);
                            lhs = "(" + lhs + ") - " + cn;
                        }
                    }
#endif
#ifdef TRUMPET_BULK2
                    // ⚠ ROUND 406 (research round 850, HYBRID_QROW_SPEC.md): the hybrid q row -- EQFN (regular emission, every wrapper
                    // and the defect as registered) at theta modes 0..nt-3, and multsint(multsint(that)) -- the sin^2-weighted row, W
                    // being radial commutes -- at mode nt-2 only: two Eq_inside_window registrations with complementary COS_EVEN masks.
                    // The row count is production's (nt-1 tested modes per radial index).
                    if (std::string(ename) == "EQFN") eqaxis_lhs[d] = lhs;      // round 423: --eq-axis-row reads the registered lhs
                    if (g_regq && d == dtop && std::string(ename) == "EQFN") {   // round 1377 (S10): replaced by the regularized block
                        if (rank == 0) std::cout << "#  --regq: the d" << d << " EQFN rows are NOT registered (replaced by the regularized S10 block)\n";
                        continue;
                    }
                    if (eqfnhybrid && std::string(ename) == "EQFN") {
                        syst.add_eq_inside_window(d, (lhs + " = 0").c_str(), 0, ntheta - 3);
                        if (!g_eqfn_groups_out.empty()) syst.add_def(d, ("LHSQ = " + lhs).c_str());   // research round 1342 (measurement)
                        if (g_qf_pad2) {                                 // round 424: the sin^2-weighted top row dropped
                            if (d == 0 && rank == 0) std::cout << "#  --qf-pad2: EQFN plain at modes 0.." << ntheta - 3 << " only (the sin^2-weighted mode " << ntheta - 2 << " row dropped)\n";
                            if (g_eqfn_plain_top || g_qf_seven) {        // research round 1342 (measurement) / 1345 (1): the plain mode-7 test
                                syst.add_eq_inside_window(d, (lhs + " = 0").c_str(), ntheta - 2, ntheta - 2);
                                if (d == 0 && rank == 0) std::cout << "#  --eqfn-plain-top: the PLAIN EQFN test at mode " << ntheta - 2 << " also registered (measurement)\n";
                            }
                            continue;
                        }
                        syst.add_eq_inside_window(d, ("multsint(multsint(" + lhs + ")) = 0").c_str(), ntheta - 2, ntheta - 2);
                        if (d == 0 && rank == 0)
                            std::cout << "#  --eqfn-hybrid: EQFN plain at modes 0.." << ntheta - 3 << ", sin^2-weighted at mode " << ntheta - 2
                                      << " (" << lhs << ")\n";
                        continue;
                    }
#endif
                    syst.add_eq_inside(d, (lhs + " = 0").c_str());
                }
        if (jacinterfaces) {
            // value and radial derivative of every field, at the outer face of
            // every domain but the last: three interfaces on this layout.
            // ⚠ MUST RESPECT --jac-fields.  Round 135's first per-field check
            // registered all six interfaces whatever was asked for, so every
            // field returned the same 162/306 and the "isolation" isolated
            // nothing.  A test that cannot vary its input reads as agreement.
            const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
#ifdef TRUMPET_BULK2
            if (pv2on) { fn[0] = "PU"; fn[1] = "PF"; fn[3] = "PB"; }    // round 357: the remainders match across interfaces
#endif
            int nif = 0;
            for (int d = 0; d < dtop; d++)
                for (int q = 0; q < 6; q++) {
                    if (!(jacfields == "all"
                          || (',' + jacfields + ',').find(std::string(",") + fn[q] + ",")
                             != std::string::npos))
                        continue;
#ifdef TRUMPET_BULK2
                    if (dfd.ok) {      // ⚠ ROUND 347: the seed's own F, dr F subtracted (DCI, DCID)
                        syst.add_eq_matching(d, OUTER_BC, (std::string(fn[q]) + " - DCI" + fn[q]).c_str());
                        syst.add_eq_matching(d, OUTER_BC, (std::string("dr(") + fn[q] + ") - DCID" + fn[q]).c_str());
                        nif += 2;
                        continue;
                    }
#endif
                    syst.add_eq_matching(d, OUTER_BC, fn[q]);
                    syst.add_eq_matching(d, OUTER_BC,
                                         (std::string("dr(") + fn[q] + ")").c_str());
                    nif += 2;
                }
            emit("FJPJ_interface_conditions", nif);
        }
        if (jacouter) {
            const std::string want = ',' + jacouterrows + ',';
            int nout = 0;
#ifdef TRUMPET_BULK2
            // ⚠ ROUND 357 (research round 703): the puncture formulation's outer conditions on the remainders, at the r = inf
            // node (add_eq_bc: the field's own tau basis, as psv):  puv  u -> 0,  pfv  phi -> 0,  pbv  B^r -> 0.  The
            // full-field rows naming PS PH BR do not exist under --pv2 and are refused.
            if (pv2on) {
                for (const char* k : {",ps,", ",psv,", ",phb,", ",phm,", ",phv,", ",brv,", ",br,"})
                    if (want.find(k) != std::string::npos) {
                        std::cerr << "FATAL: --pv2: outer row " << k << " names a full field; use puv / pfv / pbv\n";
                        return 1;
                    }
                const char* pk[3][2] = {{",puv,", "PU = 0"}, {",pfv,", "PF = 0"}, {",pbv,", "PB = 0"}};
                for (auto& x : pk)
                    if (want.find(x[0]) != std::string::npos) {
                        syst.add_eq_bc(dtop, OUTER_BC, x[1]);
                        nout++;
                        if (rank == 0) std::cout << "#  --pv2: outer row " << x[1] << " at r = inf\n";
                    }
                // ⚠ ROUND 358 (research round 708 ruling 3): pfm MIRRORS phm mode by mode on the remainder -- mode 0 the VALUE
                // phi(inf) = 0 (PH(inf) = 1 with PhbP(inf) = 1), modes 1..jmax-1 the 1/r coefficient multr(PF) = 0 (PH's modes >= 1
                // are PhbP (e^phi - 1)'s, whose 1/r coefficient is phi's since PhbP = 1 + O(r^-2); PHP has no mode >= 1).
                // psv / brv mirror as puv / pbv (PS(inf) = 1 <-> u(inf) = 0, BR(inf) = 0 <-> B^r(inf) = 0, all modes, add_eq_bc).
                if (want.find(",pfm,") != std::string::npos) {
                    if (want.find(",pfv,") != std::string::npos) { std::cerr << "FATAL: pfm and pfv are alternatives\n"; return 1; }
                    const int jmax = thetapad ? ntheta - 1 : ntheta;
                    for (int j = 0; j < jmax; j++) {
                        Index pos_cf(space.get_domain(dtop)->get_nbr_coefs());
                        pos_cf.set(1) = j;
                        if (j == 0) syst.add_eq_mode(dtop, OUTER_BC, "PF", pos_cf, 0.0);
                        else        syst.add_eq_mode(dtop, OUTER_BC, "multr(PF)", pos_cf, 0.0);
                    }
                    nout++;
                    if (rank == 0)
                        std::cout << "#  --pv2: outer pfm: PF mode 0 = 0 (value), modes 1.." << jmax - 1 << " multr(PF) = 0, " << jmax
                                  << " rows by add_eq_mode (mirrors phm)\n";
                }
            }
#endif
            // ⚠ NAMED t_Q = 0, BUT IT IS NOT THAT.  Research round 379: q_P = 0
            // is a theorem of the conformal gauge, so t_Q needs no imposing;
            // and the asymptotic condition for a 2-D Laplacian must fix the
            // ln r coefficient or the additive constant.  What this row
            // actually imposes is q = 0 AT r = r_out, a Dirichlet condition at
            // a finite radius where q is small and not zero.  It is kept, and
            // separately selectable, so that what it constrains can be
            // measured rather than argued.
            if (want.find(",q,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "multr(QF) = 0");
                nout++;
            }
            // 2 t_U + t_G = 0: Phi-bar = alpha psi^2, so the 1/r coefficient of
            // ln Phi-bar is the sum of the lapse and psi^2 coefficients.  The
            // backbone subtraction is EXPLICIT.  ⚠ Whether this one is also a
            // finite-radius Dirichlet match rather than the global statement it
            // is named for is the same question and is measured the same way.
            if (want.find(",phb,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "multr(PH) = multr(PHP)");
                nout++;
            }
#ifdef TRUMPET_BULK2
            // ⚠ ROUND 335 (research round 664): PH's mode 0 is the VALUE Phibar(inf) = 1; modes >= 1 keep the derivative
            // row multr(PH) = multr(PHP).  Mode by mode (add_eq_mode), in place of `phb`, which must not be listed too.
            if (want.find(",phm,") != std::string::npos) {
                if (want.find(",phb,") != std::string::npos) {
                    std::cerr << "FATAL: phm and phb are alternatives\n";
                    return 1;
                }
                const int jmax = thetapad ? ntheta - 1 : ntheta;     // round 341: the padded PH mode nt-1 gets no row
                for (int j = 0; j < jmax; j++) {
                    Index pos_cf(space.get_domain(dtop)->get_nbr_coefs());
                    pos_cf.set(1) = j;
                    if (j == 0) syst.add_eq_mode(dtop, OUTER_BC, "PH", pos_cf, 1.0);
                    else        syst.add_eq_mode(dtop, OUTER_BC, "multr(PH) - multr(PHP)", pos_cf, 0.0);
                }
                if (rank == 0)
                    std::cout << "#  outer phm: PH mode 0 = 1 (value), modes 1.." << jmax - 1
                              << " multr(PH) = multr(PHP), " << jmax << " rows by add_eq_mode\n";
                nout++;
            }
#endif
            // ⚠ CONTROLS, and they are the point of the measurement rather
            // than an extra.  "Most of the q row lies inside the bulk row
            // space" means nothing until it is known what a boundary row looks
            // like here: every row supported only on the outer face will have a
            // large component in a row space of codimension 12nt - 6.  These
            // are alternative outer rows of the same shape -- a plain
            // Dirichlet, a Neumann, and one on a different field -- so the q
            // row's fraction can be read against them instead of against 1.
            if (want.find(",qd,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "QF = 0");
                nout++;
            }
            if (want.find(",qn,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "dr(QF) = 0");
                nout++;
            }
            if (want.find(",ps,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "multr(PS) = 0");
                nout++;
            }
            // ⚠ THE FOUR OWED ROWS, IN THEIR SPECIFIED FORM (round 171).
            // NOTES_outer_rows.md specifies Dirichlet AT THE r = infinity NODE
            // -- psi^2(inf) = 1, beta~^r(inf) = 0, Bhat^theta(inf) = 0,
            // qbar(inf) = 0 -- because on the compact domain the value at that
            // node IS the additive constant each m = 0 mode leaves free.
            // ⚠ These are NOT the `ps` and `br` entries below: multr(PS) picks
            // the 1/r COEFFICIENT, which is a different functional.  Added so a
            // complete assembly can be built rather than approximated with the
            // rows that happened to exist.  The RHS is irrelevant to every use
            // these have; only the row space is read.
            if (want.find(",psv,") != std::string::npos) {
                // ⚠ ROUND 195: psi^2(inf) = 1, not 0.  NOTES_outer_rows.md
                // specifies it and the seed carries it (the table gives Rr = 1
                // at the r = infinity node); the 0 was the placeholder the
                // comment above declares, and round 194 measured the seed
                // failing it by exactly 1.  The ROW is unchanged, so every
                // row-space result from rounds 172-193 is untouched.
                // brv, btv and qbv are already 0, which is their specified value.
                syst.add_eq_bc(dtop, OUTER_BC, "PS = 1");
                nout++;
            }
            // ⚠ THE MISSING NODE VALUE (round 206, research round 503 ruling 3).
            // NOTES_outer_rows.md specifies Dirichlet AT THE r = infinity NODE
            // for psi^2, beta~^r, beta^^theta and qbar -- psv, brv, btv, qbv --
            // and there is no entry for Phibar.  That is why releasing
            // multr(PH) cost exactly nt: PH loses its ONLY outer row.
            // Phibar = alpha psi^2 with alpha -> 1 and psi^2 -> 1, so the node
            // value is 1, exactly parallel to psv.  With phv assembled,
            // multr(PH) is free to be the theorem-level check the draft
            // describes instead of a boundary condition.
            if (want.find(",phv,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "PH = 1");
                nout++;
            }
            if (want.find(",brv,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "BR = 0");
                nout++;
            }
            if (want.find(",btv,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "BT = 0");
                nout++;
            }
            if (want.find(",qbv,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "QB = 0");
                nout++;
            }
            if (want.find(",br,") != std::string::npos) {
                syst.add_eq_bc(dtop, OUTER_BC, "multr(BR) = 0");
                nout++;
            }
            if (jacmixed) {
                syst.add_eq_bc(dtop, OUTER_BC,
                               "multr(dr(QF)) + LAM * QF = 0");
                nout++;
                emit("FJPJ_outer_mixed_lambda", jacmixlam);
            }
            emit("FJPJ_outer_conditions", nout);
        }
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 335: the KOMAR row on the domain-1/2 interface (research round 664; radius-independent, round 333).
        // M = (1/4 pi) int (D^i alpha - K^i_j beta^j) dS_i;  Kadath's integ(f) at a boundary is 2 pi r^2 int_0^pi f sin th
        // dth, so with KG = psi^2 d_r alpha - psi^6 e^{2q} (K^r_r beta^r + K^r_th beta^th) the row is integ(KG) = 4 pi M.
        // K_ij = (D_i beta_j + D_j beta_i) / (2 alpha):  K^r_r = (beta^r d_r ln g + beta^th d_th ln g + 2 d_r beta^r) /
        // (2 alpha), K^r_th = (d_th beta^r + r^2 d_r beta^th) / (2 alpha), g = psi^4 e^{2q}, psi^2 = PS, alpha = PH / PS,
        // q = sin^2 th QF.  K^r_phi beta^phi (J^2) is not in THIS part (step 2, J = 0; research round 664); with --komar-betaphi (round 347;
        // passed by every production solve, n3b_linthroat.solve) it is carried as one more part of the same Eq_int row (Ope_kbphi, below).
        // (Comment corrected, research round 1357: it read "NOT carried".)
        // integ() is a SCALAR term; `* ones` makes it a field whose mode-0 coefficient is the integral.
        if (komar) {
            const char* kd[] = {
                "KMQ = multsint(multsint(QF))",
                "KMAL = PH / PS",
                "KMALR = dr(KMAL)",
                "KMLGR = 2 * dr(PS) / PS + 2 * dr(KMQ)",
                "KMLGT = 2 * dt(PS) / PS + 2 * dt(KMQ)",
                "KMKRR = (BR * KMLGR + BT * KMLGT + 2 * dr(BR)) / (2 * KMAL)",
                "KMKRT = (dt(BR) + multr(multr(dr(BT)))) / (2 * KMAL)",
                "KMG = PS * KMALR - PS * PS * PS * exp(2 * KMQ) * (KMKRR * BR + KMKRT * BT)"};
            // ⚠ the read-state contract (round 108): each def is READ right after it is registered, as finiteJ_register does
            for (const char* x0 : kd) {
                // ⚠ ROUND 357: under --pv2 the reconstructions stand for PS PH BR (whole-word substitution, pv2fn)
                const std::string xs = pv2on ? pv2_subst(x0, pv2fn) : std::string(x0);
                const char* x = xs.c_str();
                syst.add_def(1, x);
                const std::string nm(x, std::string(x).find(' '));
                const Kadath::Val_domain& kv = syst.give_val_def_scalar_domain(nm.c_str(), 1);
                Kadath::Index kix(space.get_domain(1)->get_nbr_points());
                (void)kv(kix);
            }
            Index pos_cf(space.get_domain(1)->get_nbr_coefs());
            syst.add_eq_mode(1, OUTER_BC, "integ(KMG) * ones", pos_cf, 4.0 * M_PI * komar_m);
            if (rank == 0)
                std::cout << "#  --komar: integ(KMG) = 4 pi x " << komar_m << " on the domain-1/2 interface (1 row)\n";
            // ⚠ ROUND 347: Komar's K^r_phi beta^phi term, one more part of the same row (stageB_horizon.hpp, Ope_kbphi)
            if (komarbphi) {
                if (stageB.empty()) { std::cerr << "FATAL: --komar-betaphi needs --stageB\n"; return 1; }
                const int ki = SysPeek::neqint(syst) - 1;
                komar_row = ki;
                Kadath::Eq_int& e = SysPeek::eqint(syst, ki);
                kbphi = new sbh::Ope_kbphi(&syst, &space, dtop, t.doms[2].r_int, havejj ? jjoverride : 0.0);
                EqIntPeek::parts_of(e).emplace_back(kbphi);
                EqIntPeek::nope_of(e)++;
                const Kadath::Term_eq tv(kbphi->action());
                if (rank == 0) {
                    std::cout << "#  --komar-betaphi: + pi int sin^3 Om(R2) int u^2 PH Om / PS^4 du dth (Eq_int row " << ki
                              << "), R2 = " << std::setprecision(12) << t.doms[2].r_int << ", J = " << (havejj ? jjoverride : 0.0)
                              << ": the term at the seed " << std::setprecision(17) << tv.get_val_d() << "\n";
                    const auto& b = kbphi->bphi;
                    std::cout << "#  --komar-betaphi: beta^phi(R2, th) at th_0, th_mid, th_last: " << b.front() << " "
                              << b[b.size() / 2] << " " << b.back() << "\n";
                }
                if (rank == 0) {
                    std::cout << "#  --komar-betaphi: beta^phi(R2, th_i), " << kbphi->bphi.size() << " Gauss nodes:";
                    for (double b : kbphi->bphi) std::cout << " " << std::setprecision(17) << b;
                    std::cout << "\n";
                }
                emit("FJPK_betaphi_term", tv.get_val_d());
                emit("FJPK_betaphi_R2_mid", kbphi->bphi[kbphi->bphi.size() / 2]);
                emit("FJPK_betaphi_R2_first", kbphi->bphi.front());
            }
            emit("FJPJ_komar_row", 1);
        }
        // ⚠ ROUND 336 (research round 665, step 3b): the HORIZON ROWS, l . (B0 F'(r_H) + C0 F(r_H)) = 0 (round 331's ruling;
        // twist: every test mode, scalar: l >= 2 with drop-top), in domain 1 at r_H, from python_bulk.py --write-horizon:
        //   `f F D th w`  w * ((d/dr)^D F(r_H, th) - the same on the seed): the LITERAL row -- B0, C0 and l are the J = 0
        //                 numbers, F_j(r_H) the field's own theta modes by an exact midpoint rule; the row is the
        //                 linearisation about the seed, so the seed's value (read at registration) is subtracted
        //   `p EQ th w`   w * EQ(r_H, th): a theta quadrature of the equations themselves (diagnostic; round 336 measured
        //                 that Kadath's point value of a PRODUCT carries its truncation -- it is not the Python row)
        // No domain boundary at r_H; J = 0 only (r_H a fixed sphere).
        // ⚠ ROUND 347: --horizon-live, the rows rebuilt on the current state (stageB_horizon.hpp), in place of the table
        if (horizonlive) {
            if (stageB.empty()) { std::cerr << "FATAL: --horizon-live needs --stageB\n"; return 1; }
            for (const char* x : {"HZQ = multsint(multsint(QF))", "HZT = multsint(multsint(multsint(multsint(QB))))"}) {
                syst.add_def(1, x);
                const std::string nm(x, std::string(x).find(' '));
                const Kadath::Val_domain& kv = syst.give_val_def_scalar_domain(nm.c_str(), 1);
                Kadath::Index kix(space.get_domain(1)->get_nbr_points());
                (void)kv(kix);
            }
            hzshared.reset(new sbh::HZShared);
            hzshared->init(&syst, &space, ntheta, havejj ? jjoverride : 0.0, t.doms[1].r_int, t.doms[2].r_int);
            hzshared->sync();
            int ntw = 0, nsc = 0;
            for (std::size_t q = 0; q < hzshared->w.size(); q++) {
                const bool tw = hzshared->rowsec[q] == 0;
                EqIntAdd::add_sum(syst, 1, std::string("HZ ") + (tw ? "twist " : "scalar ") + std::to_string(tw ? ntw : nsc),
                                  {new sbh::Ope_hz(&syst, hzshared.get(), static_cast<int>(q))});
                (tw ? ntw : nsc)++;
            }
            double rmin = 1e300, rmax = 0;
            for (double r : hzshared->rH) { rmin = std::min(rmin, r); rmax = std::max(rmax, r); }
            if (rank == 0)
                std::cout << "#  --horizon-live: " << ntw + nsc << " horizon rows (twist " << ntw << ", scalar " << nsc
                          << "), the surface on " << hzshared->NTH << " Gauss nodes: r_H " << std::setprecision(17) << rmin
                          << " .. " << rmax << " (last |f| " << hzshared->fres << ", bracketed nodes " << hzshared->nfallback << "); kernel singular values kept/dropped: twist "
                          << hzshared->svmin[0] << " / " << hzshared->svmin[1] << ", scalar " << hzshared->svmin[2] << " / "
                          << hzshared->svmin[3] << "; rebuild " << hzshared->tbuild << " s\n";
            emit("FJPH_rows", ntw + nsc);
            emit("FJPH_twist", ntw);
            emit("FJPH_scalar", nsc);
            emit("FJPH_rH_min", rmin);
            emit("FJPH_rH_max", rmax);
            emit("FJPH_rebuild_s", hzshared->tbuild);
        } else
        if (!horizontable.empty()) {
            std::ifstream fin(horizontable);
            std::string tag;
            int hnt = 0, nth = 0;
            double rh = 0, hlo = 0, hhi = 0;
            fin >> tag >> hnt >> rh >> hlo >> hhi >> nth;
            if (!fin || tag != "horizon" || hnt != ntheta) {
                std::cerr << "FATAL: --horizon-table " << horizontable << " unreadable or for nt " << hnt << " (run: "
                          << ntheta << ")\n";
                return 1;
            }
            if (std::fabs(hlo - t.doms[1].r_int) > 1e-12 * hlo || std::fabs(hhi - t.doms[2].r_int) > 1e-12 * hhi) {
                std::cerr << "FATAL: --horizon-table domain-1 bounds " << hlo << " " << hhi << " differ from the table's\n";
                return 1;
            }
            int nrows = 0, ntw = 0, nsc = 0, nparts = 0;
            bool nfield = false, fieldform = false;
            double xh = 0;
            std::string w0, sec;
            while (fin >> w0) {
                int q = 0, np = 0;
                double sc = 0;
                fin >> sec >> q >> sc >> np;
                if (w0 != "row" || !fin) { std::cerr << "FATAL: --horizon-table malformed\n"; return 1; }
                std::vector<Kadath::Ope_eq*> ops;
                for (int a = 0; a < np; a++) {
                    std::string pp, eq;
                    int der = 0;
                    double th = 0, w = 0;
                    fin >> pp >> eq;
                    if (pp == "f") { fin >> der; fieldform = true; }
                    fin >> th >> w;
                    Point M(2);
                    M.set(1) = rh * std::sin(th);
                    M.set(2) = rh * std::cos(th);
                    const Point num(space.get_domain(1)->absol_to_num(M));
                    xh = num(1);
                    // ⚠ Kadath stores every name with ONE trailing space ("QB ", "EQTW ") and its parser only matches that
                    // form; trim_spaces normalises an expression to it, exactly as System_of_eqs::add_eq_point does
                    char nrm[Kadath::LMAX];
                    if (pp == "f") {
                        Kadath::trim_spaces(nrm, (der ? "dr(" + eq + ")" : eq).c_str());
                        Kadath::Ope_eq* pt = new Kadath::Ope_point(&syst, num, syst.give_ope(1, nrm));
                        const double v0 = pt->action().get_val_d();     // the seed (no Newton step has been taken)
                        ops.push_back(new Ope_wscale(&syst, sc * w, pt, v0));
                    } else {
                        Kadath::trim_spaces(nrm, eq.c_str());
                        ops.push_back(new Ope_wscale(&syst, sc * w, new Kadath::Ope_point(&syst, num, syst.give_ope(1, nrm))));
                    }
                }
                EqIntAdd::add_sum(syst, 1, "HZ " + sec + " " + std::to_string(q), ops);
                nrows++;
                nparts += np;
                (sec == "twist" ? ntw : nsc)++;
                nfield = nfield || (np > 0 && fieldform);
            }
            if (rank == 0)
                std::cout << "#  --horizon-table: " << nrows << " horizon rows (twist " << ntw << ", scalar " << nsc
                          << ") at r_H = " << std::setprecision(12) << rh << " (domain 1, x_H = " << xh << "), "
                          << nparts << " point evaluations on " << nth << " theta nodes (form "
                          << (nfield ? "field: F and dr(F), seed subtracted" : "eq: the equations") << ")\n";
            emit("FJPJ_horizon_rows", nrows);
            emit("FJPJ_horizon_twist", ntw);
            emit("FJPJ_horizon_scalar", nsc);
        }
#endif
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 345: the stage-B rows.  MATCHING (the square set of round 343): one Eq_int per kept (field, d, mode),
        // Kadath's own mode coefficient of F or dr(F) at the inner face (Ope_mode, as add_eq_mode) MINUS the ansatz
        // part (Ope_sb).  THROAT: one Eq_int per registered row (Ope_sb), all rows or the --stageB-rows subset.
        if (sbshared) {
            const char* fnm[6] = {pv2fn[0], pv2fn[1], pv2fn[2], pv2fn[3], pv2fn[4], pv2fn[5]};   // round 357: reconstructions under --pv2
            int nmr = 0;
            // ⚠ ROUND 399 (research rounds 828-834, R3): --stageB-mcomb FILE replaces the one-row-per-kept-key registration by
            // COMBINATION rows: "MCOMB nrow ncol", then ncol matching-key indices q (kept keys), then nrow lines of ncol coefficients;
            // row r = sum_q c_rq (Kadath's mode q - the ansatz's), labelled "SBMC #r".  Without the flag: unchanged.
            if (!stageBmcomb.empty()) {
                std::ifstream fm(stageBmcomb);
                std::string tg; int nr_ = 0, nc_ = 0;
                if (!(fm >> tg >> nr_ >> nc_) || tg != "MCOMB") { std::cerr << "FATAL: --stageB-mcomb: bad header in " << stageBmcomb << "\n"; MPI_Finalize(); return 1; }
                std::vector<int> qs(nc_);
                for (int c = 0; c < nc_; c++) {
                    fm >> qs[c];
                    if (qs[c] < 0 || qs[c] >= sbshared->ev.NMK || (!sbshared->ev.mk[qs[c]].kept && !stageBlsq)) {
                        std::cerr << "FATAL: --stageB-mcomb: key " << qs[c] << " not a kept matching key\n"; MPI_Finalize(); return 1;
                    }
                }
                for (int r = 0; r < nr_; r++) {
                    std::vector<Kadath::Ope_eq*> ops;
                    for (int c = 0; c < nc_; c++) {
                        double cf = 0;
                        fm >> cf;
                        if (cf == 0.0) continue;
                        const sbe::MKey& K = sbshared->ev.mk[qs[c]];
                        const std::string ex = K.d ? std::string("dr(") + fnm[K.F] + ")" : std::string(fnm[K.F]);
                        Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                        pos_cf.set(1) = K.k;
                        char auxi[512];
                        Kadath::trim_spaces(auxi, ex.c_str());
                        ops.push_back(new Ope_wscale(&syst, cf, new Kadath::Ope_mode(&syst, INNER_BC, pos_cf, 0.0, syst.give_ope(0, auxi, INNER_BC))));
                        ops.push_back(new Ope_sb(&syst, sbshared.get(), qs[c], true, -cf));
                    }
                    if (!fm) { std::cerr << "FATAL: --stageB-mcomb: short coefficient table\n"; MPI_Finalize(); return 1; }
                    char lb[64];
                    std::snprintf(lb, sizeof lb, "SBMC #%d", r);
                    EqIntAdd::add_sum(syst, 0, lb, ops);
                    nmr++;
                }
                if (rank == 0) std::cout << "#  --stageB-mcomb: " << nr_ << " combination matching rows over " << nc_ << " kept keys (" << stageBmcomb << ")\n";
                emit("FJPJ_stageB_mcomb_rows", nr_);
            }
            for (int q = 0; q < sbshared->ev.NMK && stageBmcomb.empty(); q++) {
                const sbe::MKey& K = sbshared->ev.mk[q];
                if (!K.kept && !stageBlsq) continue;          // round 402: --stageB-lsq registers every key
                const std::string ex = K.d ? std::string("dr(") + fnm[K.F] + ")" : std::string(fnm[K.F]);
                Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                pos_cf.set(1) = K.k;
                std::vector<Kadath::Ope_eq*> ops;
                char auxi[512];
                Kadath::trim_spaces(auxi, ex.c_str());           // Kadath's names carry a trailing space (round 336)
                ops.push_back(new Kadath::Ope_mode(&syst, INNER_BC, pos_cf, 0.0, syst.give_ope(0, auxi, INNER_BC)));
                ops.push_back(new Ope_sb(&syst, sbshared.get(), q, true, -1.0));
                char lb[64];
                std::snprintf(lb, sizeof lb, "SBM %s d%d k%d", fnm[K.F], K.d, K.k);
                EqIntAdd::add_sum(syst, 0, lb, ops);
                nmr++;
            }
            std::vector<int> sel;
            if (!stageBrows.empty()) {
                std::ifstream fr(stageBrows);
                int v;
                while (fr >> v) sel.push_back(v);
            } else {
                for (int ro = 0; ro < sbshared->ev.NROW; ro++) sel.push_back(ro);
            }
            // round 346: indices >= the throat-row count are the truncation-orthogonality rows (SBO), constant linear rows
            int nsel_t = 0, nsel_o = 0;
            for (int ro : sel) {
                char lb[64];
                if (ro < 0 || ro >= sbshared->ev.NROW) {
                    std::cerr << "FATAL: --stageB-rows: row " << ro << " outside 0.." << sbshared->ev.NROW - 1 << "\n";
                    MPI_Finalize();
                    return 1;
                }
                if (ro < sbshared->ev.NTHR) {
                    const sbe::RowInfo& R = sbshared->ev.rows[ro];
                    std::snprintf(lb, sizeof lb, "SBT %s g%d #%d y%d", sbshared->ev.eqs[R.e].name.c_str(), R.g, R.i, R.part);
                    nsel_t++;
                } else {
                    std::snprintf(lb, sizeof lb, "SBO #%d", ro - sbshared->ev.NTHR);
                    nsel_o++;
                }
                EqIntAdd::add_sum(syst, 0, lb, {new Ope_sb(&syst, sbshared.get(), ro, false, 1.0)});
            }
            // ⚠ ROUND 357: --pv2-dm FILE, the delta-M throat row (in place of the Komar row, which --pv2 runs leave out except
            // as a gate)
            if (!pv2dm.empty()) {
                if (!pv2on) { std::cerr << "FATAL: --pv2-dm needs --pv2\n"; return 1; }
                std::ifstream fd(pv2dm);
                std::string tag; int n = 0;
                fd >> tag >> n;
                if (tag != "DMROW" || n != sbshared->ev.NU) { std::cerr << "FATAL: --pv2-dm: expected DMROW " << sbshared->ev.NU << "\n"; return 1; }
                std::vector<double> c(n);
                for (double& x : c) fd >> x;
                if (!fd) { std::cerr << "FATAL: --pv2-dm: truncated\n"; return 1; }
                EqIntAdd::add_sum(syst, 0, "PV2 dM", {new Ope_dm(&syst, sbshared.get(), c)});
                emit("FJPV_dM_row", 1);
                if (rank == 0) std::cout << "#  --pv2-dm: the delta-M throat row c . y = 0 (" << n << " coefficients, " << pv2dm << ")\n";
            }
            emit("FJPJ_stageB_orth_rows", nsel_o);
            emit("FJPJ_stageB_match_rows", nmr);
            emit("FJPJ_stageB_throat_rows", static_cast<double>(sel.size()));
            if (rank == 0)
                std::cout << "#  --stageB: " << nmr << " matching rows (Ope_mode - ansatz), " << nsel_t
                          << " throat rows + " << nsel_o << " orthogonality rows"
                          << (stageBrows.empty() ? " (all)" : " (subset " + stageBrows + ")") << "\n";
        }
        // ⚠ ROUND 342: the stage-A MATCHING rows, C0 and C1 per field at the inner face of domain 0, none dropped:
        //     F - ZS<F> - sum_c TAc Z0<F>c = 0,     dr(F) - dr(ZS<F>) - sum_c TAc Z1<F>c = 0
        // add_eq_bc projects on the field's own tau basis, so the padded core sets the mode count (PS PH QF BR nt-1,
        // BT nt-3, QB nt-3).
        if (!stageA.empty()) {
            const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
            int nrow = 0;
            std::map<std::string, std::set<int>> sadrop;
            if (!stageAdrop.empty()) {
                std::ifstream fd(stageAdrop);
                if (!fd) { std::cerr << "FATAL: --stageA-drop: cannot read " << stageAdrop << "\n"; return 1; }
                std::string ln;
                int nd = 0;
                while (std::getline(fd, ln)) {
                    std::istringstream is(ln);
                    std::string F; int kk;
                    if (!(is >> F) || F[0] == '#') continue;
                    if (!(is >> kk) || F == "QB") { std::cerr << "FATAL: --stageA-drop: bad line " << ln << "\n"; return 1; }
                    sadrop[F].insert(kk);
                    nd++;
                }
                emit("FJPJ_stageA_dropped", nd);
                if (rank == 0) std::cout << "#  --stageA-drop: " << nd << " C1 rows dropped from " << stageAdrop << "\n";
            }
            for (int q = 0; q < 6; q++)
                for (int d = 0; d < 2; d++) {
                    std::string e = d ? std::string("dr(") + fn[q] + ") - dr(ZS" + fn[q] + ")"
                                      : std::string(fn[q]) + " - ZS" + fn[q];
                    const std::string key = std::to_string(d) + fn[q];
                    int nt_ = 0;
                    if (saprof.count(key))
                        for (int c : saprof[key]) {
                            char b[40];
                            std::snprintf(b, sizeof b, " - TA%02d * Z%s%02d", c, key.c_str(), c);
                            e += b;
                            nt_++;
                        }
                    // ⚠ ROUND 343: a field with dropped C1 modes takes its C1 rows MODE BY MODE (add_eq_mode on the kept
                    // padded modes: COS_EVEN k <= nt-2, SIN_EVEN 1 <= k <= nt-3); every other row stays one add_eq_bc.
                    const bool permode = d == 1 && sadrop.count(fn[q]);
                    if (!permode) {
                        syst.add_eq_bc(0, INNER_BC, (e + " = 0").c_str());
                    } else {
                        const bool se = std::string(fn[q]) == "BT";
                        int kept = 0;
                        for (int kk = se ? 1 : 0; kk <= (se ? ntheta - 3 : ntheta - 2); kk++) {
                            if (sadrop[fn[q]].count(kk)) continue;
                            Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                            pos_cf.set(1) = kk;
                            syst.add_eq_mode(0, INNER_BC, e.c_str(), pos_cf, 0.0);
                            kept++;
                        }
                        if (rank == 0)
                            std::cout << "#  --stageA-drop: C1 " << fn[q] << " mode by mode, " << kept << " kept, "
                                      << sadrop[fn[q]].size() << " dropped\n";
                    }
                    nrow++;
                    if (rank == 0)
                        std::cout << "#  --stageA: C" << d << " " << fn[q] << " registered at the inner face (" << nt_
                                  << " throat columns)\n";
                }
            emit("FJPJ_stageA_row_eqs", nrow);
        }
#endif
        int inner_row_begin = -1, inner_row_end = -1;
        if (jacinner) {
            // C0 and C1 at the inner face of domain 0, for all six fields.
            // add_eq_bc at INNER_BC projects onto each field's own tau basis,
            // so the count is the sum of the six angular-mode counts twice --
            // the 12nt - 6 the specification predicts -- rather than 12*ntheta.
            const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
            // which angular family each field's tau projection lives in, and
            // how many modes it has.  These are the DECLARED bases (round 313):
            // PS/PH/QF/BR COS_EVEN nt, BT SIN_EVEN nt-2, QB COS_ODD nt-1.
            const char* fpre[6] = {"MPS", "MPH", "MQF", "MBR", "MBT", "MQB"};
            const char* npre[6] = {"NPS", "NPH", "NQF", "NBR", "NBT", "NQB"};
            const int   fn_n[6] = {NCE, NCE, NCE, NCE, NSE, NCO};
            // ⚠ the SIN_EVEN offset now lives inside the profile build (k = j+1
            // there), so every family is indexed by j from 0 here.
            const int   fk0 [6] = {0, 0, 0, 0, 0, 0};
            // ⚠ THE TOWER ENTERS ONLY BT's AND QB's C1 ROWS.  4nt C1 rows
            // (PS, PH, QF, BR) carry no unknown at all, and that is exactly the
            // inner block's net contribution 12nt - 6 - (8nt - 6) = 4nt, which
            // is round 164's number reached from the registration rather than
            // from the arithmetic.  If the placement were anywhere else the net
            // would still be 4nt but the count would not be 2nt - 3.
            const bool ftower[6] = {false, false, false, false, true, true};
            // ⚠ get_nbr_conditions() is -1 until the system is assembled, so
            // the span is COMPUTED: the inner block is 12nt - 6 rows and, with
            // --jac-outer-full refused above, it is the last block registered.
            const bool in_half = (jacinnermode == "half");
            const bool in_net  = (jacinnermode == "net");
            // ⚠ ROUND 187: the TWO-ENDED isometry block.  Under the composite
            // r -> M^2/4r, theta -> pi-theta, phi -> -phi (the human, round
            // 463: phi flips J and theta flips J, so together J -> J, which is
            // why the radial inversion alone is not an isometry of a spinning
            // end), each field is even or odd at the minimal surface and gets
            // ONE condition per angular mode either way:
            //     even  ->  dr(F) = 0        odd  ->  F = 0
            // so the block is 6nt - 3 for all 2^6 assignments and the system is
            // SQUARE before any parity is chosen.  ⚠ That is why the observable
            // is the NULLITY and not the count: round 185's `half` was square
            // with nullity 0, and square is not determined.
            const bool in_iso = (jacinnermode == "iso");
            if (in_iso && static_cast<int>(isoparity.size()) != 6) {
                if (rank == 0)
                    std::cerr << "FATAL: --jac-inner-mode iso needs "
                                 "--iso-parity with six characters E/O, got \""
                              << isoparity << "\"\n";
                MPI_Finalize();
                return 15;
            }
            if (in_iso && jacmatch) {
                if (rank == 0)
                    std::cerr << "FATAL: --jac-inner-mode iso with --jac-match;"
                                 " the isometry block replaces the matching"
                                 " unknowns, it does not carry them.\n";
                MPI_Finalize();
                return 16;
            }
            auto ampwant = [](const std::string& list, const char* nm) {
                if (list.empty()) return false;
                return (',' + list + ',').find(std::string(",") + nm + ",")
                       != std::string::npos;
            };
            // ⚠ REFUSE ON g0 != 0.  For those fields C1 is a genuine Robin
            // condition (round 195), so replacing it would REMOVE a real
            // condition and the near-kernel count would be reporting that
            // rather than the diagnosis.  QF and QB are the only two with
            // g0 = 0 and they are the only two the ruling names.
            for (int q = 0; q < 6; q++)
                if ((ampwant(ampdir, fn[q]) || ampwant(amppin, fn[q]))
                    && q != 2 && q != 5) {
                    if (rank == 0)
                        std::cerr << "FATAL: --inner-amp-* names " << fn[q]
                                  << ", whose g0 is not 0; its C1 row is a "
                                     "genuine Robin condition and replacing it "
                                     "would remove a real condition.\n";
                    MPI_Finalize();
                    return 18;
                }
            if ((!ampdir.empty() || !amppin.empty()) && !jacmatch) {
                if (rank == 0)
                    std::cerr << "FATAL: --inner-amp-* without --jac-match; "
                                 "there are no amplitudes to impose on.\n";
                MPI_Finalize();
                return 18;
            }
            int nin = 0, g = 0, tw = 0, namp = 0;
            for (int q = 0; q < 6; q++) {
                std::string c0 = std::string(fn[q]);
                std::string c1 = std::string("dr(") + fn[q] + ")";
                std::string camp;
                if (jacmatch) {
                    // ⚠ 40, not 16: " - G00 * dr(MPS00)" is 18 characters and
                    // the 16-byte buffer TRUNCATED it silently into a string the
                    // parser rejected with "= needed for equations".  The
                    // compiler warned; the build output was tailed two lines and
                    // the warning was missed.
                    char b[40];
                    // ⚠ ROUND 195: THE SAME G ENTERS C1, DIFFERENTIATED.  Round
                    // 194 found C1 collapsing to dr(F) = 0; restoring the
                    // profile's radial factor alone did not change it, because
                    // the grade-0 unknowns were written into C0 ONLY -- C1 took
                    // tower terms and nothing else, so with the tower removed it
                    // carried no unknown at all.  The matching condition is
                    // value AND slope against the SAME amplitude, so G must
                    // appear in both rows; C0 and C1 then eliminate it to round
                    // 436's Robin condition X'S - XS' = 0 with S = r^{g0}M(th).
                    const int gbase = g;
                    for (int j = 0; j < fn_n[q]; j++) {
                        // the break control: BT's grade-0 amplitude gets a
                        // COS_EVEN profile, which its SIN_EVEN row cannot
                        // represent, so the column must stop being single-row.
                        const char* pre = (jacmatchbreak && q == 4) ? "MCE"
                                                                   : fpre[q];
                        const int k = (jacmatchbreak && q == 4) ? j : j + fk0[q];
                        std::snprintf(b, sizeof b, " - G%02d * %s%02d", g++, pre, k);
                        c0 += b;
                    }
                    for (int j = 0; j < fn_n[q]; j++) {
                        const char* pre = (jacmatchbreak && q == 4) ? "MCE"
                                                                    : fpre[q];
                        std::snprintf(b, sizeof b, " - G%02d * dr(%s%02d)",
                                      gbase + j, pre, j + fk0[q]);
                        c1 += b;
                    }
                    // ⚠ C0 AND C1 DETERMINE G AND G_1 TOGETHER (research round
                    // 511 ruling 2').  The grade-1 amplitude enters both rows
                    // against the NEXT profile in the rho = r^n series, so the
                    // 12nt - 6 matching rows carry 12nt - 6 unknowns and their
                    // net contribution to the inner count is ZERO -- which is
                    // what leaves the 6nt - 3 recursion rows as the inner
                    // condition, and what keeps the system square.
                    if (jacrec) {
                        for (int j = 0; j < fn_n[q]; j++) {
                            std::snprintf(b, sizeof b, " - H%02d * %s%02d",
                                          gbase + j, npre[q], j + fk0[q]);
                            c0 += b;
                        }
                        for (int j = 0; j < fn_n[q]; j++) {
                            std::snprintf(b, sizeof b, " - H%02d * dr(%s%02d)",
                                          gbase + j, npre[q], j + fk0[q]);
                            c1 += b;
                        }
                    }
                    // the amplitude row  sum_j G_j M_j = 0, projected onto the
                    // SAME tau basis the C0/C1 rows use, so it is one condition
                    // per angular mode and the count does not move.
                    for (int j = 0; j < fn_n[q]; j++) {
                        std::snprintf(b, sizeof b, "%sG%02d * %s%02d",
                                      j ? " + " : "", gbase + j, fpre[q],
                                      j + fk0[q]);
                        camp += b;
                    }
                    if (ftower[q] && !jacmatchnotower)
                        for (int j = 0; j < fn_n[q]; j++) {
                            std::snprintf(b, sizeof b, " - T%02d * %s%02d",
                                          tw++, fpre[q], j + fk0[q]);
                            c1 += b;
                        }
                }
                if (in_iso) {
                    const char pc = isoparity[q];
                    if (pc != 'E' && pc != 'O') {
                        if (rank == 0)
                            std::cerr << "FATAL: --iso-parity character " << q
                                      << " is '" << pc << "', not E or O\n";
                        MPI_Finalize();
                        return 15;
                    }
                    // even -> dr(F) = 0 ; odd -> F = 0.  Same count either way.
                    syst.add_eq_bc(0, INNER_BC,
                                   ((pc == 'E' ? c1 : c0) + " = 0").c_str());
                    nin++;
                } else if (in_net) {
                    // the 4nt rows that carry no matching unknown
                    if (q < 4) { syst.add_eq_bc(0, INNER_BC,
                                                (c1 + " = 0").c_str()); nin++; }
                } else if (in_half) {
                    syst.add_eq_bc(0, INNER_BC, (c0 + " = 0").c_str()); nin++;
                } else {
                    const bool aD = ampwant(ampdir, fn[q]);
                    const bool aP = ampwant(amppin, fn[q]);
                    if (aD && aP) {
                        if (rank == 0)
                            std::cerr << "FATAL: " << fn[q] << " is in BOTH "
                                         "--inner-amp-dir and --inner-amp-pin; "
                                         "that would replace both rows and the "
                                         "field would carry no inner condition."
                                      << "\n";
                        MPI_Finalize();
                        return 18;
                    }
                    syst.add_eq_bc(0, INNER_BC, ((aP ? camp : c0) + " = 0").c_str());
                    syst.add_eq_bc(0, INNER_BC, ((aD ? camp : c1) + " = 0").c_str());
                    nin += 2;
                    if (aD || aP) namp += fn_n[q];
                }
            }
            // ⚠ REGISTERED HERE, NOT WITH THE MATCHING UNKNOWNS.  Ope_def
            // EVALUATES its expression in the constructor, and the first SUM
            // in the emission segfaults when the defs are added before the
            // bulk equations while the identical string through --extra-def,
            // added after them, is fine.  So the defs go in immediately
            // before the rows that need them, which is also where they
            // belong: nothing earlier reads them.
            if (balancel2 && (g1replace || droptephi || jacrecearly || !jacrec)) {
                if (rank == 0)
                    std::cerr << "FATAL: --balance-l2 needs --jac-recursion at"
                                 " the LATE site, and refuses --grade1-replace"
                                 " and --drop-tephi (all three rewrite TEPHI)\n";
                MPI_Finalize();
                return 23;
            }
            if (maximality && (!balancel2 || g1replace || jacaxisres)) {
                if (rank == 0)
                    std::cerr << "FATAL: --maximality needs --balance-l2 and"
                                 " refuses --grade1-replace and --jac-axisres\n";
                MPI_Finalize();
                return 24;
            }
#ifndef THROATTH_HAS_MAX
            if (maximality) {
                if (rank == 0)
                    std::cerr << "FATAL: --maximality: this binary's throat"
                                 " header carries no TMAX (q-regular only)\n";
                MPI_Finalize();
                return 25;
            }
#endif
            if (g1replace && (jacrecearly || droptephi || !jacrec)) {
                if (rank == 0)
                    std::cerr << "FATAL: --grade1-replace needs --jac-recursion"
                                 " at the LATE site and without --drop-tephi"
                                 " (both rewrite TEPHI's modes)\n";
                MPI_Finalize();
                return 22;
            }
            if (jacrec && jacrecearly) {
                try {
                    // ⚠ DOMAIN 0 ONLY.  These rows live at the inner face
                    // and nowhere else, and the pure-angular profiles are
                    // filled with ZERO at the compact domain's r = infinity
                    // node -- so SPS vanishes there, log(SPS) is -inf, and
                    // reading the chain across all three domains evaluates an
                    // amplitude reconstruction that has no meaning outside
                    // domain 0.
                    Trumpet::throatth_register(syst, space, ntheta,
                                               0, dtop,
                                               std::getenv("THROATTH_NOREAD")
                                                   == nullptr);
                } catch (const std::exception& ex) {
                    if (rank == 0)
                        std::cerr << "FATAL: throatth_register threw: "
                                  << ex.what() << "\n";
                    MPI_Finalize();
                    return 20;
                }
                if (rank == 0)
                    std::cout << "#  --jac-recursion: " << NG
                              << " grade-1 unknowns, "
                              << Trumpet::throatth_rows().size()
                              << " theta-ODE rows registered\n";
            }
            // ⚠ THE RECURSION ROWS -- the inner boundary condition itself
            // (research round 504).  Each is projected onto its own parity's
            // tau basis, so the six contribute nt-1 + nt + nt-2 + nt + nt + nt
            // = 6nt - 3, exactly the grade-1 block they close.  The count is
            // asserted here rather than trusted, because it is the whole
            // reason the system stays square.
            // ⚠ THROATTH_MAX truncates the def table for bisection, and then
            // the rows do not exist -- asking for them aborts on an unknown
            // name, which is what every bisection run was actually dying of
            // before this gate went in.
            if (jacrec && jacrecearly
                && std::getenv("THROATTH_MAX") == nullptr) {
                // ⚠ MEASURED, NOT DECLARED.  The first version summed the
                // emitter's own mode table and asserted that -- which checks
                // the table against itself and passed while the assembly came
                // out one row over.  get_nbr_conditions() before and after is
                // what the system actually did with each row.
                int nrec = 0, k = 0;
                for (const auto& r : Trumpet::throatth_rows()) {
                    const int before = syst.get_nbr_conditions();
                    syst.add_eq_bc(0, INNER_BC,
                                   (std::string(r.first) + " = 0").c_str());
                    const int got = syst.get_nbr_conditions() - before;
                    const int want = Trumpet::throatth_row_modes(k, ntheta);
                    if (rank == 0)
                        std::cout << "#  --jac-recursion: " << r.first
                                  << "  declared " << want << "  assembled "
                                  << got << (got == want ? "" : "   <-- ***")
                                  << "\n";
                    nrec += got;
                    k++;
                }
                if (nrec != NG) {
                    if (rank == 0)
                        std::cerr << "FATAL: the recursion rows project onto "
                                  << nrec << " conditions, not " << NG
                                  << " = 6nt - 3; the system cannot be square."
                                  << "\n";
                    MPI_Finalize();
                    return 21;
                }
                emit("FJPJ_recursion_rows", nrec);
                if (rank == 0)
                    std::cout << "#  --jac-recursion: " << nrec
                              << " conditions from 6 rows (6nt - 3 = " << NG
                              << ")\n";
            }
            emit("FJPJ_inner_conditions", nin);
            emit("FJPJ_amp_rows", namp);
            if (rank == 0 && namp)
                std::cout << "#  --inner-amp: " << namp << " amplitude rows"
                          << (ampdir.empty() ? "" : ("  dir=" + ampdir))
                          << (amppin.empty() ? "" : ("  pin=" + amppin))
                          << "\n";
            if (in_iso && rank == 0)
                std::cout << "# iso parity " << isoparity
                          << "  (E -> dr(F)=0, O -> F=0)\n";
            emit("FJPJ_inner_mode_half", in_half ? 1.0 : 0.0);
            emit("FJPJ_inner_mode_net", in_net ? 1.0 : 0.0);
            if (jacmatch) {
                emit("FJPJ_match_grade0_used", g);
                emit("FJPJ_match_tower_used", tw);
            }
        }
        if (jacouterfull) {
            const char* fn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
            const int ofd = (jacouterfulldom < 0) ? dtop : jacouterfulldom;
            if (ofd > dtop) {
                if (rank == 0)
                    std::cerr << "FATAL: --jac-outer-full-dom " << ofd
                              << " is beyond dtop = " << dtop << "\n";
                MPI_Finalize();
                return 14;
            }
            int nof = 0;
            for (int q = 0; q < 6; q++) {
                syst.add_eq_bc(ofd, OUTER_BC,
                               (std::string(fn[q]) + " = 0").c_str());
                syst.add_eq_bc(ofd, OUTER_BC,
                               (std::string("dr(") + fn[q] + ") = 0").c_str());
                nof += 2;
            }
            emit("FJPJ_outer_full_conditions", nof);
            emit("FJPJ_outer_full_dom", ofd);
            // the radius the block now lives at: the outer bound of that
            // domain, which for the compact domain is infinity.
            emit("FJPJ_outer_full_radius",
                 (ofd == ndom - 1) ? std::numeric_limits<double>::infinity()
                                   : bounds[ofd + 1]);
        }
        // ⚠ LATE, AND THAT IS A SEQUENCING RULE, NOT A PREFERENCE.  Ope_def
        // EVALUATES its expression in its constructor, and the first SUM in
        // the emission segfaults at every earlier point tried -- with the
        // matching unknowns, and again immediately before the rows that need
        // it -- while the identical string through --extra-def, after the
        // whole equation set, is fine.  Registered here, the last point
        // before sec_member() is called.  --jac-recursion-early keeps the
        // failing placement reachable as the standing control (round 513
        // ruling 2): if THROATTH_MAX=34 there ever stops segfaulting,
        // something changed and this rule is no longer describing the
        // library it was written against.
        if (jacrec && !jacrecearly) {
            // ⚠ THE MINIMAL REPRODUCTION, env-gated.  Round 213 said "the
            // first + in the emission" and that was WRONG: the amplitude defs
            // are themselves sums over the G block and they register.  This
            // narrows it -- each line is tried in order and the last one
            // printed is the shape that fails.
            if (std::getenv("THROATTH_MINREPRO")) {
                const char* probe[] = {
                    "ZT1 = (PS + PH)",            // two FIELDS
                    "ZT2 = (ACE00 + ACE01)",      // two CSTS
                    "ZT3 = (PS * ACE00)",         // field x cst
                    "ZT4 = (ZT3 + ZT3)",          // sum of two named defs
                    "ZT5 = (G00 * ACE00)",        // UNKNOWN x cst
                    "ZT6 = (ZT5 + ZT5)",          // sum of two unknown-defs
                    "ZT7 = (ZT5 + ZT3)",          // one of each
                    "ZTA = (G00 * ACE00 + G01 * ACE01)",       // 2-term sum
                    "ZTB = (ZTA + ZTA)",                       // sum of those
                    "ZTC = (G00 * ACE00 + G01 * ACE01 + G02 * ACE02)",
                    "ZTD = (ZTC + ZTC)",                       // 3-term
                    "ZTE = (G00 * ACE00 + G01 * ACE01 + G02 * ACE02 + G03 * ACE03)",
                    "ZTF = (ZTE + ZTE)",                       // 4-term
                    "ZTG = (G00 * ACE00 + G01 * ACE01 + G02 * ACE02 + G03 * ACE03 + G04 * ACE04)",
                    "ZTH = (ZTG + ZTG)",                       // 5-term
                    // ⚠ S-PREFIXED NAME, registered the ordinary way: if this
                    // sum dies the trigger is the NAME (is_tensor reading
                    // "SPS" as S with indices P,S), and if it lives the
                    // trigger is throatth_register's add_def(dd, ...) loop.
                    "SQQ = (G00 * ACE00 + G01 * ACE01 + G02 * ACE02 + G03 * ACE03 + G04 * ACE04)",
                    "ZTI = (SQQ + ZTG)",
                    "ZT8 = (SPS + SPH)",          // the emission's shape
                };
                for (const char* q : probe) {
                    std::printf("minrepro %s\n", q);
                    std::fflush(stdout);
                    syst.add_def(q);
                }
                std::printf("minrepro ALL SIX REGISTERED\n");
                std::fflush(stdout);
            }
            // ⚠ ONE EVALUATION FIRST, and it is a probe of the mechanism
            // rather than a superstition: the only placement where these defs
            // register is --extra-def's, which is past sec_member().  If what
            // that buys is a lazily-sized scratch pool -- Ope_add takes TWO
            // OperandScratchLeases at once -- then forcing one evaluation here
            // is the whole fix; if it is not, this costs one assembly and
            // rules the hypothesis out.
            if (std::getenv("THROATTH_NOPRIME") == nullptr) {
                Kadath::Array<double> warm(syst.sec_member());
                (void)warm;
            }
            try {
                // ⚠ DOMAIN 0 ONLY.  These rows live at the inner face
                // and nowhere else, and the pure-angular profiles are
                // filled with ZERO at the compact domain's r = infinity
                // node -- so SPS vanishes there, log(SPS) is -inf, and
                // reading the chain across all three domains evaluates an
                // amplitude reconstruction that has no meaning outside
                // domain 0.
                Trumpet::throatth_register(syst, space, ntheta,
                                   0, dtop,
                                   std::getenv("THROATTH_NOREAD")
                                   == nullptr, g1replace
#ifdef THROATTH_HAS_MAX
                                   , maximality
#endif
#ifdef THROATTH_HAS_U2
                                   , g2u2
#endif
                                   );
            } catch (const std::exception& ex) {
                if (rank == 0)
                std::cerr << "FATAL: throatth_register threw: "
                          << ex.what() << "\n";
                MPI_Finalize();
                return 20;
            }
            if (rank == 0)
                std::cout << "#  --jac-recursion: " << NG
                      << " grade-1 unknowns, "
                      << Trumpet::throatth_rows().size()
                      << " theta-ODE rows registered\n";
        }
        // ⚠ THE RECURSION ROWS -- the inner boundary condition itself
        // (research round 504).  Each is projected onto its own parity's
        // tau basis, so the six contribute nt-1 + nt + nt-2 + nt + nt + nt
        // = 6nt - 3, exactly the grade-1 block they close.  The count is
        // asserted here rather than trusted, because it is the whole
        // reason the system stays square.
        // ⚠ THROATTH_MAX truncates the def table for bisection, and then
        // the rows do not exist -- asking for them aborts on an unknown
        // name, which is what every bisection run was actually dying of
        // before this gate went in.
        if (jacrec && !jacrecearly
            && std::getenv("THROATTH_MAX") == nullptr) {
            int nrec = 0, k = 0;
            // ⚠ MEASURED, NOT DECLARED.  The first version summed the
            // emitter's own mode table and asserted that -- which checks the
            // table against itself, and it passed while the assembly came out
            // one row over.  get_nbr_conditions() before and after is what the
            // system actually did with each row.
            for (const auto& r : Trumpet::throatth_rows()) {
                // ⚠ get_nbr_conditions() IS NOT A RUNNING COUNT -- it came
                // back 2269 before the first row and 0 after, so it recomputes
                // rather than accumulates and cannot measure one row.  The
                // declared table is what is summed here; the REAL check is
                // FJPJ_rows against FJPJ_cols at the end, which is what caught
                // this table being one short.
                std::string eqt = std::string(r.first) + " = 0";
                if (droptephi && std::string(r.first) == "TEPHI") {
                    eqt = r.first;
                    char tb[32];
                    for (int q = 1; q < ntheta; q++) {
                        std::snprintf(tb, sizeof tb, " - WP%02d * MCE%02d",
                                      q, q);
                        eqt += tb;
                    }
                    eqt += " = 0";
                    if (rank == 0)
                        std::cout << "#  --drop-tephi: " << eqt.substr(0, 60)
                                  << " ...\n";
                }
                const std::string rn(r.first);
                if (g2u2 && rn == "TESIG") {
                    // TESIG with its u2 part (E_q(-2) + 2 E_sigma(-2), u2 in)
                    eqt = "TESIG + DTSIG = 0";
                    if (rank == 0)
                        std::cout << "#  --grade2-u2: TESIG registered as "
                                  << eqt << "\n";
                }
                if (balancel2 && rn == "TEPHI") {
                    // mode 0 ONLY: its ell >= 2 is replaced by the balance's.
                    Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                    syst.add_eq_mode(0, INNER_BC, rn.c_str(), pos_cf, 0.0);
                    nrec += 1;
                    emit("FJPJ_balancel2_tephi_cut", ntheta - 1);
                    if (rank == 0)
                        std::cout << "#  --balance-l2: TEPHI at mode 0 only (1"
                                     " condition, was " << ntheta << "); its "
                                  << ntheta - 1 << " ell >= 2 modes go to the"
                                     " balance\n";
                } else if (maximality && rn == "TEQFN") {
                    // mode 0 ONLY: its ell >= 2 modes go to TMAX below.
                    Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                    syst.add_eq_mode(0, INNER_BC, rn.c_str(), pos_cf, 0.0);
                    nrec += 1;
                    if (rank == 0)
                        std::cout << "#  --maximality: TEQFN at mode 0 only (1"
                                     " condition, was " << ntheta << ")\n";
                } else if (g1replace && (rn == "TEPHI" || rn == "TEQFN")) {
                    // mode 0 ONLY: the ell >= 2 content of these two is
                    // vacuous on the grade-1 block and is replaced below.
                    Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                    syst.add_eq_mode(0, INNER_BC, (rn).c_str(), pos_cf, 0.0);
                    nrec += 1;
                    if (rank == 0)
                        std::cout << "#  --grade1-replace: " << rn
                                  << " at mode 0 only (1 condition, was "
                                  << Trumpet::throatth_row_modes(k, ntheta)
                                  << ")\n";
                } else {
                    syst.add_eq_bc(0, INNER_BC, eqt.c_str());
                    nrec += Trumpet::throatth_row_modes(k, ntheta);
                }
                k++;
            }
            if (g1replace) {
                int nadd = 0;
                for (const auto& r : Trumpet::throatth_replace()) {
                    for (int q = 1; q < ntheta; q++) {
                        Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                        pos_cf.set(1) = q;
                        syst.add_eq_mode(0, INNER_BC, r.first, pos_cf, 0.0);
                        nadd++;
                    }
                    if (rank == 0)
                        std::cout << "#  --grade1-replace: " << r.first
                                  << " = " << r.second << " at modes 1.."
                                  << ntheta - 1 << " (" << ntheta - 1
                                  << " conditions)\n";
                }
                nrec += nadd;
                emit("FJPJ_g1replace_rows", nadd);
                emit("FJPJ_g1replace_cut", 2 * (ntheta - 1));
            }
            if (maximality) {
                for (int q = 1; q < ntheta; q++) {
                    Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                    pos_cf.set(1) = q;
                    syst.add_eq_mode(0, INNER_BC, "TMAX", pos_cf, 0.0);
                }
                nrec += ntheta - 1;
                emit("FJPJ_maximality_rows", ntheta - 1);
                emit("FJPJ_maximality_teqfn_cut", ntheta - 1);
                if (rank == 0)
                    std::cout << "#  --maximality: TMAX = M(theta) registered at"
                                 " modes 1.." << ntheta - 1 << " by add_eq_mode ("
                              << ntheta - 1 << " conditions), in place of TEQFN's\n";
            }
            if (balancel2 && nrec == NG - (ntheta - 1)) {
                // the cut is paid for by the balance's nt rows below, less
                // the SBAL column: checked as SQUARE by FJPJ_rows/FJPJ_cols
                nrec += ntheta - 1;
            }
            if (nrec != NG) {
                if (rank == 0)
                std::cerr << "FATAL: the recursion rows project onto "
                          << nrec << " conditions, not " << NG
                          << " = 6nt - 3; the system cannot be square."
                          << "\n";
                MPI_Finalize();
                return 21;
            }
            // ⚠ THE BALANCE ROW, at the LATE site -- that is the one the
            // production invocation reaches.  --jac-recursion-early is what
            // selects the early branch, and registering there gave one new
            // COLUMN and ZERO new rows, which the count caught before any
            // solve was attempted.
            // ⚠ AND IT IS NOT COUNTED WITH get_nbr_conditions(), for the
            // reason recorded twenty lines up: that call RECOMPUTES rather
            // than accumulates and cannot measure one row.  The real check is
            // FJPJ_rows against FJPJ_cols; the declared count is nt because
            // the row is COS_EVEN.
            // ⚠ THE AXIS RESIDUE ROW.  Built here rather than in the
            // emitter because it is not a theta-ODE: it is an algebraic
            // relation among the scalar matching unknowns, and the emitter's
            // whole vocabulary is trig monomials in theta.
            if (jacaxisres) {
                const int NCE = ntheta, NSE = ntheta - 2;
                std::string sgps, sgbr, shps, shbr, sgbt;
                char b[64];
                for (int j = 0; j < NCE; j++) {
                    std::snprintf(b, sizeof b, "%sG%02d", j ? " + " : "", j);
                    sgps += b;
                    std::snprintf(b, sizeof b, "%sH%02d", j ? " + " : "", j);
                    shps += b;
                    std::snprintf(b, sizeof b, "%sG%02d", j ? " + " : "",
                                  3 * ntheta + j);
                    sgbr += b;
                    std::snprintf(b, sizeof b, "%sH%02d", j ? " + " : "",
                                  3 * ntheta + j);
                    shbr += b;
                }
                for (int j = 0; j < NSE; j++) {
                    std::snprintf(b, sizeof b, "%s%d * G%02d",
                                  j ? " + " : "", 4 * (j + 1),
                                  4 * ntheta + j);
                    sgbt += b;
                }
                char nb[64];
                std::snprintf(nb, sizeof nb, "%.17g", nexp);
                // ⚠ NO LEADING UNARY MINUS -- the condition is negated
                // wholesale instead.
                // ⚠ AND IT CANNOT GO THROUGH add_eq_bc.  The expression is
                // PURELY SCALAR: every factor is a G/H unknown, so there is
                // no field to project onto a tau basis and the assembly
                // segfaults (it does register and log first, so the log line
                // is not proof the row took -- the count is).  Multiplying by
                // the cst ACE00 == 1 gives it an angular carrier that is
                // identically theta-independent, so mode 0 IS the residue and
                // every other mode is exactly zero; add_eq_mode then takes
                // that one coefficient and yields ONE row, where add_eq_bc
                // would yield nt of which nt-1 are identically zero.
                std::string eq = "((" + sgps + ") * ((" + sgbt + ") + "
                    + nb + " * (" + shbr + ")) + 3 * " + nb
                    + " * (" + sgbr + ") * (" + shps + ")) * ACE00";
                Index pos_cf(space.get_domain(0)->get_nbr_coefs());
                syst.add_eq_mode(0, INNER_BC, eq.c_str(), pos_cf, 0.0);
                emit("FJPJ_axisres_rows", 1);
                if (rank == 0)
                    std::cout << "#  --jac-axisres: TRES registered at n = "
                              << nb << " by add_eq_mode, 1 scalar condition "
                                 "(rows +1, columns +0); " << eq.substr(0, 60)
                              << " ...\n";
            }
            if (jacbalance && Trumpet::throatth_balance() != nullptr) {
                const std::string bal = std::string(Trumpet::throatth_balance())
                    + (g2u2 ? " + DTBAL" : "") + " - SPH * SBAL = 0";
                syst.add_eq_bc(0, INNER_BC, bal.c_str());
                if (g2u2 && rank == 0)
                    std::cout << "#  --grade2-u2: TBAL registered as " << bal
                              << "\n";
                emit("FJPJ_balance_rows", ntheta);
                if (rank == 0)
                    std::cout << "#  --jac-balance: TBAL - SPH*SBAL registered"
                                 ", declared " << ntheta << " modes (net "
                              << ntheta - 1 << " conditions against 1 new "
                                 "unknown)\n";
            }
#ifdef THROATTH_HAS_U2
            if (g2u2) {
                // E_sigma(-2) with u2, all nt COS_EVEN modes: the nt rows that
                // pay for the nt UU columns.
                syst.add_eq_bc(0, INNER_BC, "TSIGU = 0");
                emit("FJPJ_grade2u2_rows", ntheta);
                if (rank == 0)
                    std::cout << "#  --grade2-u2: TSIGU = E_sigma(-2) (u2 in) = 0"
                                 " registered, declared " << ntheta << " modes"
                                 " (rows +" << ntheta << ", cols +" << ntheta
                              << ")\n";
            }
#endif
            emit("FJPJ_recursion_rows", nrec);
            if (rank == 0)
                std::cout << "#  --jac-recursion: " << nrec
                      << " conditions from 6 rows (6nt - 3 = " << NG
                      << ")\n";
        }
        // ---- --newton-delta: apply the external step BEFORE anything is read
        if (!newtondelta.empty()) {
            const int nu = syst.get_nbr_unknowns();
            std::vector<double> dv(nu, 0.0);
            std::ifstream df(newtondelta);
            if (!df) {
                if (rank == 0)
                    std::cerr << "FATAL: cannot open --newton-delta "
                              << newtondelta << "\n";
                MPI_Finalize();
                return 19;
            }
            std::string tok; int idx; double val; int nread = 0;
            while (df >> tok) {
                if (tok != "d") { std::getline(df, tok); continue; }
                df >> idx >> val;
                if (idx < 0 || idx >= nu) {
                    if (rank == 0)
                        std::cerr << "FATAL: --newton-delta index " << idx
                                  << " outside [0, " << nu << ")\n";
                    MPI_Finalize();
                    return 19;
                }
                dv[idx] = val; nread++;
            }
            if (nread != nu) {
                // ⚠ REFUSE on a short file.  A delta with missing entries is a
                // DIFFERENT step, silently, and the iteration would converge to
                // something nobody asked for.
                if (rank == 0)
                    std::cerr << "FATAL: --newton-delta has " << nread
                              << " entries, needs " << nu << "\n";
                MPI_Finalize();
                return 19;
            }
            // ⚠ THE FIELDS ARE SNAPSHOT FIRST.  "max|dF| / max|F|" is the
            // quantity that was 2-5 for the exact step and must be O(alpha)
            // here, and it has no answer unless the pre-step state is held
            // somewhere xx_to_vars_delta cannot reach.
            Scalar DS0(PS), DH0(PH), DF0(QF), DR0(BR), DT0(BT), DB0(QB);
            Kadath::Array<double> X(nu);
            double dmax = 0.0;
            for (int i = 0; i < nu; i++) {
                X.set(i) = dv[i];
                dmax = std::max(dmax, std::fabs(dv[i]));
            }
            int conte = 0;
            space.xx_to_vars_variable_domains(&syst, X, conte);
            syst.xx_to_vars_delta(X, conte);
            emit("FJPN_delta_applied", 1.0);
            emit("FJPN_delta_max", dmax);
            emit("FJPN_delta_n", nu);
            if (rank == 0)
                std::cout << "#  --newton-delta applied: " << nu
                          << " entries, max|d| = " << dmax << "\n";
            {   // the field-space size of the step just applied
                const char* dn[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
                const Scalar* p0[6] = {&DS0, &DH0, &DF0, &DR0, &DT0, &DB0};
                const Scalar* p1[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
                if (rank == 0)
                    std::cout << "#  dstep  fld  max|dF|        max|F|         "
                                 "rel\n";
                for (int q = 0; q < 6; q++) {
                    double dm = 0.0, fm = 0.0;
                    for (int d = 0; d <= dtop; d++) {
                        Index ix(space.get_domain(d)->get_nbr_points());
                        do {
                            const double a = (*p0[q])(d)(ix), c2 = (*p1[q])(d)(ix);
                            if (!std::isfinite(a) || !std::isfinite(c2)) continue;
                            fm = std::max(fm, std::fabs(a));
                            dm = std::max(dm, std::fabs(c2 - a));
                        } while (ix.inc());
                    }
                    emit(std::string("FJPN_ddmax_") + dn[q], dm);
                    emit(std::string("FJPN_dfmax_") + dn[q], fm);
                    emit(std::string("FJPN_ddrel_") + dn[q], fm > 0.0 ? dm / fm : 0.0);
                    if (rank == 0) {
                        char line[160];
                        std::snprintf(line, sizeof line,
                                      "%-3s  %-14.6e %-14.6e %-14.6e",
                                      dn[q], dm, fm, fm > 0.0 ? dm / fm : 0.0);
                        std::cout << "#  dstep  " << line << "\n";
                    }
                }
            }
            if (!fieldspost.empty() && rank == 0) {
                std::ofstream ff(fieldspost);
                ff << "# field values AFTER --newton-delta, by --dump-fields-post\n";
                ff << "fields PS PH QF BR BT QB\n";
                ff << std::setprecision(17);
                const Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
                for (int d = 0; d <= dtop; d++) {
                    Index ix(space.get_domain(d)->get_nbr_points());
                    do {
                        ff << "val " << d << " " << ix(0) << " " << ix(1)
                           << " " << t.pts[d][ix(0)].r
                           << " " << space.get_domain(d)->get_coloc(2)(ix(1));
                        for (int q = 0; q < 6; q++)
                            ff << " " << (*fp[q])(d)(ix);
                        ff << "\n";
                    } while (ix.inc());
                }
                std::cout << "#  --dump-fields-post: written to "
                          << fieldspost << "\n";
#ifdef TRUMPET_BULK2
                // ⚠ ROUND 362 (research round 722): under --pv2 the unknowns are the remainders PU PF PB (PS PH BR hold the
                // seed), so the post-delta state is also written as FILE.rem (PU PF QF PB BT QB, as --solve-out's .rem) and
                // the stage-B scalars as FILE.sb -- a Jacobian null vector applied as --newton-delta, read back on the nodes.
                if (pv2on) {
                    std::ofstream fr(fieldspost + ".rem");
                    fr << "# remainders AFTER --newton-delta (--pv2)\nfields PU PF QF PB BT QB\n" << std::setprecision(17);
                    const Scalar* rp[6] = {pv2rem[0], pv2rem[1], &QF, pv2rem[2], &BT, &QB};
                    for (int d = 0; d <= dtop; d++) {
                        Index ix(space.get_domain(d)->get_nbr_points());
                        do {
                            fr << "val " << d << " " << ix(0) << " " << ix(1) << " " << t.pts[d][ix(0)].r << " "
                               << space.get_domain(d)->get_coloc(2)(ix(1));
                            for (int q = 0; q < 6; q++) fr << " " << (*rp[q])(d)(ix);
                            fr << "\n";
                        } while (ix.inc());
                    }
                    if (sbshared) sbshared->write_sb(fieldspost + ".sb");
                    std::cout << "#  --dump-fields-post (--pv2): also " << fieldspost << ".{rem,sb}\n";
                }
#endif
            }
        }
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 347: every Eq_int row with a stored b0 != 0 gets one more part, the constant -b0, summed LAST
        if (dfd.ok) {
            const int ni = SysPeek::neqint(syst);
            if (ni != static_cast<int>(dfd.eqint.size())) {
                std::cerr << "FATAL: --defect: " << ni << " Eq_int rows, the store has " << dfd.eqint.size() << "\n";
                return 1;
            }
            int nap = 0;
            for (int i = 0; i < ni; i++) {
                if (SysPeek::eqint_label(syst, i) != dfd.eqint[i].first) {
                    std::cerr << "FATAL: --defect: Eq_int row " << i << " is '" << SysPeek::eqint_label(syst, i)
                              << "', the store's '" << dfd.eqint[i].first << "'\n";
                    return 1;
                }
                if (dfd.eqint[i].second == 0.0) continue;
                Kadath::Eq_int& e = SysPeek::eqint(syst, i);
                auto& P = EqIntPeek::parts_of(e);
                P.emplace_back(new Ope_const(&syst, P.empty() ? 0 : P[0]->get_dom(), -dfd.eqint[i].second));
                EqIntPeek::nope_of(e)++;
                nap++;
            }
            if (rank == 0)
                std::cout << "#  --defect: " << nap << " of " << ni << " Eq_int rows carry a constant -b0 (the rest store 0)\n";
            emit("FJPD_eqint_corrected", nap);
        }
        // ⚠ ROUND 423 (research rounds 888-889): --eq-axis-row -- the E_q AXIS ROWS, AFTER the defect store's rows (store unchanged): per
        // bulk domain d and radial node i (r = inf skipped), Ope_point(registered EQFN lhs at (x_i, theta = 0)) = the sum of its theta
        // coefficients (every mode, the top included).  dgglse's least-squares set (app_lsq); the imposed set is unchanged.
        if (g_qf_pad2) {                          // round 424: q~'s top unknown theta mode pinned to 0 (see g_qf_pad2)
            if (!eqfnhybrid || !thetapad) { std::cerr << "FATAL: --qf-pad2 needs --eqfn-hybrid and --theta-pad\n"; return 1; }
            int npin = 0;
            for (int d = 0; d <= dtop; d++) {
                const Kadath::Domain* dm = space.get_domain(d);
                const int nr = dm->get_nbr_coefs()(0);
                const int imax = d == 0 ? nr - 2 : nr - 3;
                for (int i = 0; i <= imax; i++) {
        if (g_regq) {                     // round 1377 (SOLVER_S10, author-approved side build): the regularized d2 q-test block,
                                          // registered AFTER the defect store's rows (positional) -- raw EQFN: no stored defect
            static std::unique_ptr<rq::RQShared> rqshared;
            rqshared.reset(new rq::RQShared);
            rqshared->init(&syst, dtop, t.doms[dtop].r_int, havejj ? jjoverride : 0.0);
            rqshared->sync();
            for (std::size_t q = 0; q < rqshared->val.size(); q++)
                EqIntAdd::add_sum(syst, dtop, rqshared->labels[q], {new rq::Ope_rq(&syst, rqshared.get(), static_cast<int>(q))});
            if (rank == 0)
                std::cout << "#  --regq: " << rqshared->val.size() << " regularized d" << dtop << " rows (S10: k0 14 + end, k1 c1..14, k2..6 c0..12 + end, border R_7(0)), face b = "
                          << std::setprecision(17) << t.doms[dtop].r_int << ", J = " << (havejj ? jjoverride : 0.0) << "\n";
        }
                    Index pc(dm->get_nbr_coefs());
                    pc.set(0) = i;
                    pc.set(1) = ntheta - 2;
                    const int before = SysPeek::neqint(syst);
                    syst.add_eq_val_mode(d, "QF", pc, 0.0);
                    std::get<0>((EqListPeek::eqints_mut(syst))[before]) = "QP7 " + std::to_string(d) + " " + std::to_string(i);
                    npin++;
                }
            }
            if (rank == 0) std::cout << "#  --qf-pad2: " << npin << " pins of q~'s theta mode " << ntheta - 2 << " (Eq_int QP7, imposed)\n";
            emit("FJPQ_pins", npin);
        }
        if (g_qf_seven && (!g_qf_pad2 || !stageBlsq)) { std::cerr << "FATAL: --qf-seven-test needs --qf-pad2 and --stageB-lsq\n"; return 1; }
        if (g_qf_endF) {                          // research round 1342: remedy (c), the F-moment of QF at u = 0 (see g_qf_endF)
            if (!g_qf_pad2 || !stageBlsq) { std::cerr << "FATAL: --qf-endpoint-f needs --qf-pad2 and --stageB-lsq\n"; return 1; }
            const int nk = ntheta - 1;                                  // QF's active cosine modes k = 0..nt-2 (mode nt-2 pinned to 0)
            std::vector<double> Fw(nk, 0.0);
            {   // sin^2 7th / sin^2 th = 7 + 2 sum_{k=1..6} (7 - k) cos 2k th: the ratio (7, 12, 10, 8, 6, 4, 2), mode nt-2 = 7 zero
                const int N = ntheta - 2;
                double nrm = 0;
                for (int k = 0; k < N; k++) { Fw[k] = k == 0 ? N : 2.0 * (N - k); nrm += Fw[k] * Fw[k]; }
                for (int k = 0; k < N; k++) Fw[k] /= std::sqrt(nrm);
            }
            // the row: sum_k F_k (QF's theta-mode-k coefficient on the outer boundary, u = 0) -- Kadath's Ope_mode, as the matching rows
            // read their keys at r_m (Ope_mode on INNER_BC); names carry one trailing space (trim_spaces, round 336)
            char qfn[16];
            Kadath::trim_spaces(qfn, "QF");
            std::vector<Kadath::Ope_eq*> ops;
            for (int k = 0; k < nk; k++) {
                if (Fw[k] == 0.0) continue;
                Index pos_cf(space.get_domain(dtop)->get_nbr_coefs());
                pos_cf.set(1) = k;
                ops.push_back(new Ope_wscale(&syst, Fw[k], new Kadath::Ope_mode(&syst, OUTER_BC, pos_cf, 0.0, syst.give_ope(dtop, qfn, OUTER_BC))));
            }
            EqIntAdd::add_sum(syst, dtop, "QFE F", ops);
            if (rank == 0) {
                std::cout << "#  --qf-endpoint-f: one least-squares row <F, QF(u = 0)> = 0 in domain " << dtop << " (Eq_int QFE F, OUTER_BC modes); F =";
                for (int k = 0; k < nk; k++) std::cout << " " << std::setprecision(6) << Fw[k];
                std::cout << "\n";
            }
            emit("FJPQ_endpoint_rows", 1);
        }
        if (g_eq_axis_swap) {                     // round 440 (see g_eq_axis_swap): the AXS rows, imposed (default classification)
            if (!eqfnplain || !stageBlsq || g_eq_axis_row) { std::cerr << "FATAL: --eq-axis-swap needs --eqfn-hybrid and --stageB-lsq (and not --eq-axis-row)\n"; return 1; }
            int nax = 0;
            for (int d = 0; d <= dtop; d++) {
                if (!eqaxis_lhs.count(d)) { std::cerr << "FATAL: --eq-axis-swap: EQFN not registered in domain " << d << "\n"; return 1; }
                const Kadath::Domain* dm = space.get_domain(d);
                const int nr = dm->get_nbr_points()(0);
                char nrm[Kadath::LMAX];
                Kadath::trim_spaces(nrm, eqaxis_lhs[d].c_str());
                for (int i = 1; i < nr - 1; i++) {
                    Index ix(dm->get_nbr_points());
                    ix.set(0) = i;
                    if (!std::isfinite(dm->get_radius()(ix))) continue;
                    Point num(2);
                    num.set(1) = dm->get_coloc(1)(i);
                    num.set(2) = 0.0;
                    EqIntAdd::add_sum(syst, d, "AXS " + std::to_string(d) + " " + std::to_string(i),
                                      {new Kadath::Ope_point(&syst, num, syst.give_ope(d, nrm))});
                    nax++;
                }
            }
            if (rank == 0) std::cout << "#  --eq-axis-swap: " << nax << " E_q axis rows (Eq_int AXS), imposed\n";
            emit("FJPA_axis_swap_rows", nax);
        }
        if (g_eq_axis_row) {
            if (!eqfnplain || !stageBlsq) { std::cerr << "FATAL: --eq-axis-row needs --eqfn-plain / --eqfn-hybrid and --stageB-lsq\n"; return 1; }
            int nax = 0;
            for (int d = 0; d <= dtop; d++) {
                if (!eqaxis_lhs.count(d)) { std::cerr << "FATAL: --eq-axis-row: EQFN not registered in domain " << d << "\n"; return 1; }
                const Kadath::Domain* dm = space.get_domain(d);
                const int nr = dm->get_nbr_points()(0);
                char nrm[Kadath::LMAX];
                Kadath::trim_spaces(nrm, eqaxis_lhs[d].c_str());
                for (int i = 0; i < nr; i++) {
                    Index ix(dm->get_nbr_points());
                    ix.set(0) = i;
                    if (!std::isfinite(dm->get_radius()(ix))) continue;
                    Point num(2);
                    num.set(1) = dm->get_coloc(1)(i);
                    num.set(2) = 0.0;
                    EqIntAdd::add_sum(syst, d, "AXQ " + std::to_string(d) + " " + std::to_string(i),
                                      {new Kadath::Ope_point(&syst, num, syst.give_ope(d, nrm))});
                    nax++;
                }
                if (rank == 0) std::cout << "#  --eq-axis-row: domain " << d << ": " << eqaxis_lhs[d] << " at theta = 0\n";
            }
            if (rank == 0) std::cout << "#  --eq-axis-row: " << nax << " E_q axis rows (Eq_int AXQ), least-squares set\n";
            emit("FJPA_axis_rows", nax);
            const Kadath::Array<double> b0(syst.sec_member());   // the rows' values at the registered state (every rank)
            if (rank == 0) {
                std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
                syst.classify_equation_row_metadata(rmeta);
                const auto& EI = EqListPeek::eqints(syst);
                for (const auto& rw : rmeta)
                    if (rw.equation_type == "Eq_int" && rw.eq_index >= 0 && rw.eq_index < static_cast<int>(EI.size()) &&
                        std::get<0>(EI[rw.eq_index]).rfind("AXQ ", 0) == 0)
                        std::cout << "#  AXQ0 " << std::get<0>(EI[rw.eq_index]) << " " << std::setprecision(17) << b0(rw.row) << "\n";
            }
        }
        // ⚠ ROUND 346 (iii-c): the wall time of one residual evaluation (sec_member), every rank
        const auto t_res0 = std::chrono::steady_clock::now();
#endif
        Kadath::Array<double> bb(syst.sec_member());
#ifdef TRUMPET_BULK2
        if (std::getenv("STAGEB_CACHE_AUDIT_PAIR")) {   // round 1363 (cache audit; default off): a SECOND state (an --ff-state file: S lines set nodes),
            // evaluated in the same process after the first -- the colliding-pair test of the horizon / axial caches (STAGEB_CACHE_AUDIT=1 logs)
            std::map<std::string, Scalar*> tgt2 = {{"PS", &PS}, {"PH", &PH}, {"QF", &QF}, {"BR", &BR}, {"BT", &BT}, {"QB", &QB}};
            std::ifstream fs2(std::getenv("STAGEB_CACHE_AUDIT_PAIR"));
            std::string kind2, F2;
            int d2_, i2_, j2_, nl2 = 0;
            double v2_;
            while (fs2 >> kind2 >> F2 >> d2_ >> i2_ >> j2_ >> v2_) {
                Index ix(space.get_domain(d2_)->get_nbr_points());
                ix.set(0) = i2_; ix.set(1) = j2_;
                const double old2 = (*tgt2.at(F2))(d2_)(ix);
                tgt2.at(F2)->set_domain(d2_).set(ix) = kind2 == "M" ? old2 * (1.0 + v2_) : (kind2 == "S" ? v2_ : old2 + v2_);
                nl2++;
            }
            const Kadath::Array<double> bb2(syst.sec_member());
            double mx2 = 0;
            for (int r = 0; r < bb2.get_size(0); r++) mx2 = std::max(mx2, std::fabs(bb2(r)));
            if (rank == 0) std::cout << "#  CACHEAUDIT PAIR: second state (" << nl2 << " nodes) evaluated in the same process; max|R2| " << std::setprecision(6) << mx2 << "\n";
        }
        if (!pv2resid.empty() && rank == 0) {      // ⚠ ROUND 359 (gates P1-P2): every row, Kadath's classification of it
            std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
            syst.classify_equation_row_metadata(rmeta);
            std::ofstream fo(pv2resid);
            fo << std::setprecision(17);
            const auto& EL = EqListPeek::eqs(syst);
            const auto& EI = EqListPeek::eqints(syst);
            for (std::size_t q = 0; q < EL.size(); q++) fo << "EQ " << q << " " << std::get<1>(EL[q]) << " " << std::get<0>(EL[q]) << "\n";
            for (std::size_t q = 0; q < EI.size(); q++) fo << "EI " << q << " " << std::get<1>(EI[q]) << " " << std::get<0>(EI[q]) << "\n";
            for (const auto& m : rmeta)
                fo << "R " << m.row << " " << (m.row >= 0 && m.row < bb.get_size(0) ? bb(m.row) : std::nan("")) << " " << m.dom << " "
                   << m.eq_index << " " << m.eq_local_row << " " << m.equation_type << "\n";
            std::cout << "#  --pv2-resid: " << rmeta.size() << " rows (" << bb.get_size(0) << " residual entries) -> " << pv2resid << "\n";
        }
        if (!eqintout.empty() && rank == 0) {      // ⚠ ROUND 357 (gate P0b): every Eq_int row's value at this state, labelled
            std::ofstream fo(eqintout);
            fo << std::setprecision(17);
            for (int i = 0; i < SysPeek::neqint(syst); i++) fo << i << " " << bb(i) << " " << SysPeek::eqint_label(syst, i) << "\n";
            std::cout << "#  --eqint-out: " << SysPeek::neqint(syst) << " Eq_int rows -> " << eqintout << "\n";
        }
#endif
#ifdef TRUMPET_BULK2
        if (!defstore.empty() && rank == 0) {
            const int ni = SysPeek::neqint(syst);
            for (int i = 0; i < ni; i++)
                dfs << "E " << i << ' ' << bb(i) << ' ' << SysPeek::eqint_label(syst, i) << '\n';
            dfs.close();
            std::cout << "#  --defect-store: " << ni << " Eq_int rows and the bulk / interface fields -> " << defstore << "\n";
        }
        // ⚠ ROUND 348 gate (h-c): --fd-komar FILE -- for each listed column c, the Komar row's Jacobian entry (do_col_J) against
        // the fourth-order central difference (-f(2h) + 8 f(h) - 8 f(-h) + f(-2h)) / 12h of the row's value (sec_member), the
        // unknown moved by Kadath's own update (xx_to_vars_delta subtracts its argument); at h and h/2
        if (!fdkomar.empty() && komar_row >= 0) {
            std::ifstream fc(fdkomar);
            std::vector<int> cols;
            double h0 = 1e-4;
            std::string w0;
            int frow = komar_row;                       // "row N" in the file: test row N instead of the Komar row
            bool part = false;                          // "kbphi": difference the beta^phi PART's value alone (its only QB
                                                        // dependence: the row's QB columns are that part's derivative)
            while (fc >> w0) {
                if (w0 == "h") fc >> h0;
                else if (w0 == "row") fc >> frow;
                else if (w0 == "kbphi") part = true;
                else cols.push_back(std::stoi(w0));
            }
            const int nu = syst.get_nbr_unknowns();
            auto shift = [&](int c, double d) {
                Kadath::Array<double> X(nu);
                X = 0.0;
                X.set(c) = -d;
                int conte = 0;
                syst.xx_to_vars_delta(X, conte);
            };
            // (the part's value is read from the residual evaluation itself: Kadath refreshes the variables' terms there)
            auto f = [&]() { const double v = Kadath::Array<double>(syst.sec_member())(frow); return part ? kbphi->last : v; };
            double worst = 0;
            // the Jacobian entries from ONE sequential pass over every column, as the dump loop computes them: do_col_J
            // called on isolated columns returned different values (round 348; the first column of each field / domain
            // block agreed, later ones did not), and the dump's sequential values are what the finite difference matches
            std::map<int, double> jcol;
            {
                const std::set<int> want(cols.begin(), cols.end());
                for (int c = 0; c < nu; c++) {
                    Kadath::Array<double> col(syst.do_col_J(c));
                    if (want.count(c)) jcol[c] = col(frow);
                }
            }
            for (int c : cols) {
                const double jc = jcol[c];
                double fd[2];
                for (int lev = 0; lev < 2; lev++) {
                    const double h = h0 / (1 << lev);
                    shift(c, h);      const double f1 = f();
                    shift(c, h);      const double f2 = f();
                    shift(c, -3 * h); const double fm1 = f();
                    shift(c, -h);     const double fm2 = f();
                    shift(c, 2 * h);
                    fd[lev] = (-f2 + 8 * f1 - 8 * fm1 + fm2) / (12 * h);
                }
                const double rel = std::fabs(jc - fd[1]) / std::max(std::fabs(jc), 1e-300);
                if (std::fabs(jc) > 0) worst = std::max(worst, rel);
                if (rank == 0)
                    std::cout << "#  --fd-komar: column " << c << "  J " << std::setprecision(15) << jc << "  FD(h) " << fd[0]
                              << "  FD(h/2) " << fd[1] << "  |J - FD(h/2)| / |J| " << std::setprecision(3) << rel
                              << "  (FD(h) vs FD(h/2) " << std::fabs(fd[0] - fd[1]) / std::max(std::fabs(fd[1]), 1e-300) << ")\n";
            }
            emit("FJPK_fd_worst_rel", worst);
            if (rank == 0) std::cout << "#  --fd-komar: " << cols.size() << " columns, row " << frow << ", worst relative " << worst << " (h " << h0 << ")\n";
        }
        // ⚠ ROUND 347: --hz-dump, the live horizon's state (for the independent check of gate iv-b)
        if (hzshared && !hzdump.empty() && rank == 0) {
            std::ofstream hf(hzdump);
            hf << std::setprecision(17);
            const auto& h = *hzshared;
            hf << "HZ " << h.NT << " " << h.NTH << " " << h.Jv << " " << h.re.size() << " " << h.cF.size() << " " << h.w.size() << "\n";
            for (int m = 0; m < h.NTH; m++) {
                hf << "node " << h.th[m] << " " << h.W[m] << " " << h.rH[m];
                for (double x : h.Jt[m]) hf << " " << x;
                hf << "\n";
            }
            for (std::size_t i = 0; i < h.re.size(); i++) hf << "row " << h.re[i] << " " << h.rk[i] << "\n";
            for (std::size_t c = 0; c < h.cF.size(); c++) hf << "col " << h.cF[c] << " " << h.cj[c] << "\n";
            for (const auto* M : {&h.A0, &h.B0, &h.C0, &h.Ab}) {
                hf << "mat";
                for (double x : *M) hf << " " << x;
                hf << "\n";
            }
            for (int m = 0; m < h.NTH; m++) {
                hf << "nodesv " << h.xith[m];
                for (int a = 0; a < 6; a++) hf << " " << h.nodesv[static_cast<size_t>(m) * 6 + a];
                hf << "\n";
            }
            for (std::size_t q = 0; q < h.w.size(); q++) {
                hf << "w " << h.rowsec[q] << " " << h.sc[q] << " " << h.val[q];
                for (double x : h.w[q]) hf << " " << x;
                hf << "\n";
            }
            std::cout << "#  --hz-dump: " << hzdump << "\n";
        }
#endif
#ifdef TRUMPET_BULK2
        {
            const double tr = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_res0).count();
            emit("FJPT_residual_s", tr);
            if (rank == 0) std::cout << "#  timing: one residual evaluation (sec_member) " << tr << " s\n";
        }
        // ⚠ ROUND 346: --jac-dump-mpi -- the dump's columns assembled on every rank (column c on rank c mod nproc, as
        // do_newton distributes them), sent to rank 0, and written below exactly as the serial loop writes them
        std::vector<std::vector<double>> mpicols;
        if (jacmpi && !jacdump.empty()) {
            int nproc = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &nproc);
            const int nr_ = syst.get_nbr_conditions(), nc_ = syst.get_nbr_unknowns();
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<double> mine;
            for (int c = rank; c < nc_; c += nproc) {
                Kadath::Array<double> col(syst.do_col_J(c));
                for (int r = 0; r < nr_; r++) mine.push_back(col(r));
            }
            double tl = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), tmax = 0, tmin = 0;
            MPI_Reduce(&tl, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(&tl, &tmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                mpicols.assign(nc_, std::vector<double>());
                for (int p = 0; p < nproc; p++) {
                    std::vector<double> buf;
                    const int cnt = p < nc_ ? (nc_ - p + nproc - 1) / nproc : 0;
                    if (p == 0) buf.swap(mine);
                    else {
                        buf.resize(static_cast<size_t>(cnt) * nr_);
                        if (cnt) MPI_Recv(buf.data(), cnt * nr_, MPI_DOUBLE, p, 346, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    }
                    for (int a = 0; a < cnt; a++)
                        mpicols[p + a * nproc].assign(buf.begin() + static_cast<size_t>(a) * nr_,
                                                      buf.begin() + static_cast<size_t>(a + 1) * nr_);
                }
                const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                emit("FJPT_jac_mpi_ranks", nproc);
                emit("FJPT_jac_mpi_assembly_max_s", tmax);
                emit("FJPT_jac_mpi_assembly_min_s", tmin);
                emit("FJPT_jac_mpi_total_s", tg);
                std::cout << "#  --jac-dump-mpi: " << nc_ << " columns on " << nproc << " ranks, assembly " << tmin << " .. "
                          << tmax << " s per rank, gathered at " << tg << " s\n";
            } else if (!mine.empty()) {
                MPI_Send(mine.data(), static_cast<int>(mine.size()), MPI_DOUBLE, 0, 346, MPI_COMM_WORLD);
            }
        }
#endif
        const int nrow = syst.get_nbr_conditions();
        const int ncol = syst.get_nbr_unknowns();
        {   // ⚠ the RHS is what distinguishes "no tail" from "the backbone's
            // tail": a row imposing SOME falloff assembles and counts exactly
            // like the right one, and only the residual tells them apart.
            double bmax = 0.0;
            int bnf = 0;
            for (int r = 0; r < nrow; r++) {
                if (!std::isfinite(bb(r))) { bnf++; continue; }
                bmax = std::max(bmax, std::fabs(bb(r)));
            }
            emit("FJPJ_rhs_max", bmax);
            // ⚠ THE DOMAIN TEST (research round 508 ruling 3).  Phibar =
            // alpha psi^2 > 0 and 1/Phibar is in the emission, so a step that
            // drives Phibar through zero leaves the operator's DOMAIN and the
            // assembly is NaN -- which round 209 found only by re-assembling
            // by hand, after reporting the residual.  It is counted here
            // because std::max(x, NaN) returns x: FJPJ_rhs_max cannot see a
            // NaN, exactly as do_newton's own max could not in round 201.
            double phmin = 1e300;
            int phnf = 0;
            for (int d = 0; d <= dtop; d++) {
                Index ip(space.get_domain(d)->get_nbr_points());
                do {
                    const double v = PH(d)(ip);
                    if (!std::isfinite(v)) { phnf++; continue; }
                    phmin = std::min(phmin, v);
                } while (ip.inc());
            }
            emit("FJPJ_min_PH", phmin);
            emit("FJPJ_nonfinite_PH", phnf);
            emit("FJPJ_nonfinite_rhs", bnf);
            emit("FJPJ_in_domain", (phmin > 0.0 && phnf == 0 && bnf == 0)
                                   ? 1.0 : 0.0);
            if (rank == 0)
                std::cout << "#   domain test: min Phibar " << phmin
                          << ", non-finite  Phibar " << phnf
                          << "  rhs " << bnf
                          << (phmin > 0.0 && phnf == 0 && bnf == 0
                              ? "   IN DOMAIN\n" : "   *** OUT OF DOMAIN ***\n");
            emit("FJPJ_outer_perturb", outerpert);
            emit("FJPJ_outer_perturb_pow", outerpow);
        }
        emit("FJPJ_rows", nrow);
        emit("FJPJ_cols", ncol);
        emit("FJPJ_m_minus_n", nrow - ncol);
        if (rank == 0 && !jacdump.empty()) {
            std::ofstream fh(jacdump);
            fh << "# Jacobian of the finite-J BULK operator (no BC rows)  rows "
               << nrow << " cols " << ncol << "\n";
            fh << "# ntheta " << ntheta << " dtop " << dtop << "\n";
            fh << std::setprecision(17);
            for (int r = 0; r < nrow; r++)
                fh << "rhs " << r << " " << bb(r) << "\n";
            if (!basisprobe.empty()) {
                // only the RHS is read; the columns would cost ncol solves and
                // carry no information about the plant.
                emit("FJPJ_nnz", 0.0);
                std::cout << "# basis-probe RHS written to " << jacdump << "\n";
            } else {
            long long nnz = 0;
            // ---- THE INCIDENCE CONTROL for --jac-match ---------------------
            // ⚠ WHAT THIS CHECKS, AND WHY IT IS THE RIGHT CHECK.  Each matching
            // unknown is specified to be the amplitude of ONE angular mode of
            // ONE field, so its Jacobian column must have EXACTLY ONE nonzero,
            // and that row must be an inner row, and the map unknown -> row
            // must be injective.  An amplitude whose profile is not
            // representable in the basis its row is projected onto (round 103
            // measured cos(theta) falling outside the scalar COS_EVEN span)
            // would alias across modes.
            // ⚠ IT DOES NOT TEST THE BASIS ASSIGNMENT.  --jac-match-break was
            // written expecting it to and measured that it does not; see the
            // note at that flag's declaration.  What it tests is that the
            // matching block is an INCIDENCE block: one row per unknown, one
            // unknown per row, coefficient -1, every row inside the inner
            // block.  That is what the kernel measurement rests on.
            const int nmatch = jacmatch ? (match_ncol_after - match_ncol_before)
                                        : 0;
            if (jacmatch) {
                inner_row_begin = nrow - (12 * ntheta - 6);
                inner_row_end = nrow;
                emit("FJPJ_inner_row_begin", inner_row_begin);
                emit("FJPJ_inner_row_end", inner_row_end);
            }
            // ⚠ THE THRESHOLD IS A TOLERANCE, NOT `!= 0.0`.  The first version
            // of this check counted raw nonzeros and reported 8 of 34 columns
            // single-row; every column in fact carried ONE entry of -1 and up
            // to four more at 1e-17, which are the tau transform's roundoff.
            // A check that cannot tell -1 from 1e-17 reports on the arithmetic.
            const double MC_TOL = 1e-10;
            int mc_min = 1 << 30, mc_max = 0, mc_ok = 0, mc_outside = 0;
            double mc_vmin = 1e300, mc_vmax = 0.0;
            std::vector<int> mc_row;
#ifdef TRUMPET_BULK2
            const auto t_dump0 = std::chrono::steady_clock::now();
#endif
            for (int c = 0; c < ncol; c++) {
#ifdef TRUMPET_BULK2
                Kadath::Array<double> col(nrow);
                if (!mpicols.empty()) { for (int r = 0; r < nrow; r++) col.set(r) = mpicols[c][r]; }
                else col = syst.do_col_J(c);
#else
                Kadath::Array<double> col(syst.do_col_J(c));
#endif
                double cmax = 0.0;
                if (c < nmatch)
                    for (int r = 0; r < nrow; r++)
                        cmax = std::max(cmax, std::fabs(col(r)));
                int ccount = 0, crow = -1;
                for (int r = 0; r < nrow; r++)
                    if (col(r) != 0.0) {
                        fh << "J " << r << " " << c << " " << col(r) << "\n";
                        nnz++;
                        if (c < nmatch && std::fabs(col(r)) > MC_TOL * cmax) {
                            ccount++; if (crow < 0) crow = r;
                        }
                    }
                if (c < nmatch) {
                    mc_min = std::min(mc_min, ccount);
                    mc_max = std::max(mc_max, ccount);
                    mc_vmin = std::min(mc_vmin, cmax);
                    mc_vmax = std::max(mc_vmax, cmax);
                    if (ccount == 1) { mc_ok++; mc_row.push_back(crow); }
                    if (crow >= 0 && (crow < inner_row_begin
                                      || crow >= inner_row_end)) mc_outside++;
                }
            }
            if (jacmatch) {
                std::vector<int> u(mc_row);
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                emit("FJPJ_match_cols", nmatch);
                emit("FJPJ_match_col_nnz_min", mc_min == (1 << 30) ? -1 : mc_min);
                emit("FJPJ_match_col_nnz_max", mc_max);
                emit("FJPJ_match_single_row_cols", mc_ok);
                emit("FJPJ_match_distinct_rows", int(u.size()));
                emit("FJPJ_match_rows_outside_inner", mc_outside);
                emit("FJPJ_match_col_absmax_min", mc_vmin);
                emit("FJPJ_match_col_absmax_max", mc_vmax);
                std::cout << "#   --jac-match: " << nmatch << " unknown columns, "
                          << mc_ok << " single-row, " << u.size()
                          << " distinct rows, " << mc_outside
                          << " outside the inner block\n";
            }
            emit("FJPJ_nnz", double(nnz));
            emit("FJPJ_density", double(nnz) / (double(nrow) * double(ncol)));
#ifdef TRUMPET_BULK2
            if (hzshared && rank == 0) {
                std::cout << "#  --horizon-live cost: " << hzshared->nbuild << " rebuilds " << hzshared->tbuild << " s; "
                          << hzshared->nder << " derivative evaluations " << hzshared->tder << " s; " << hzshared->ncall
                          << " row calls; r_H spread " << hzshared->xHspread << "; max |x_H change| per rebuild:";
                for (double d : hzshared->drHhist) std::cout << " " << d;
                std::cout << "\n";
                emit("FJPH_nbuild", hzshared->nbuild);
                emit("FJPH_tbuild", hzshared->tbuild);
                emit("FJPH_nder", hzshared->nder);
                emit("FJPH_tder", hzshared->tder);
            }
            if (kbphi && rank == 0) {
                std::cout << "#  --komar-betaphi cost: " << kbphi->ncall << " evaluations " << kbphi->tcost << " s\n";
                emit("FJPK_tcost", kbphi->tcost);
            }
#endif

#ifdef TRUMPET_BULK2
            {
                const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dump0).count();
                emit("FJPT_dump_loop_s", td);
                std::cout << "#  timing: the dump loop (" << (mpicols.empty() ? "serial assembly + write" : "write of the gathered columns")
                          << ") " << td << " s\n";
            }
#endif
            std::cout << "# bulk Jacobian written to " << jacdump << "\n";
            if (!rowmeta.empty()) {
                std::ofstream rm(rowmeta + ".rows"), cm(rowmeta + ".cols"),
                    em(rowmeta + ".eqs");
                syst.dump_tagged_jacobian_metadata_csv(rm, cm);
                std::vector<Kadath::System_of_eqs::RowMetadata> rmeta;
                syst.classify_equation_row_metadata(rmeta);
                const auto& EL = EqListPeek::eqs(syst);
                const auto& EI = EqListPeek::eqints(syst);
                em << "# kind index dom expression\n";
                for (std::size_t q = 0; q < EL.size(); q++)
                    em << "eq " << q << " " << std::get<1>(EL[q]) << " "
                       << std::get<0>(EL[q]) << "\n";
                for (std::size_t q = 0; q < EI.size(); q++)
                    em << "eqint " << q << " " << std::get<1>(EI[q]) << " "
                       << std::get<0>(EI[q]) << "\n";
                emit("FJPJ_rowmeta_rows", int(rmeta.size()));
                emit("FJPJ_rowmeta_matches", int(rmeta.size()) == nrow ? 1 : 0);
                emit("FJPJ_rowmeta_eqs", int(EL.size()));
                emit("FJPJ_rowmeta_eqints", int(EI.size()));
                std::cout << "#   --dump-rowmeta: " << rmeta.size()
                          << " row tags (" << nrow << " rows), " << EL.size()
                          << " equations + " << EI.size()
                          << " integral equations -> " << rowmeta << ".*\n";
            }
            }
        }

        // ---- --newton: THE SOLVE (round 201) ------------------------------
        // ⚠ WHAT IS READ, AND WHY NOT do_newton's OWN NUMBER.  do_newton
        // reports max |residual| over rows.  The six equations carry no radial
        // prefactor and their leading grades run to r^{-2n-2} (round 190), so
        // at r_m = 5.4e-3 a bulk row's natural size is ~1e11 and the absolute
        // max is a statement about the worst-scaled row, not about the solve.
        // The reading is round 198's RELATIVE C1 diagnostic, per field, before
        // and after, plus the FIELD CHANGE -- because at cond ~ 2.6e18 a
        // backward-stable solve drives the residual down whatever the step is,
        // and only the size and smoothness of the step separates a real
        // correction from amplified roundoff.
#ifdef TRUMPET_BULK2
        // ⚠ ROUND 405 (research round 848, task 2; DIAGNOSTIC): --apply-step FILE EPS -- a vector X in Kadath's column space (one value
        // per unknown, in do_col_J's order = a --dump's .cols order) applied to the state exactly as a Newton step is applied
        // (Space::xx_to_vars_variable_domains, System_of_eqs::xx_to_vars_delta: var -= EPS X), before the Newton block; with no
        // Newton the --dump-eqvals / --pv2-resid outputs then read the state - EPS X.  Without the flag nothing changes.
        if (!applystep.empty()) {
            const int nu = syst.get_nbr_unknowns();
            std::ifstream fx(applystep);
            Kadath::Array<double> X(nu);
            int got = 0;
            double xv;
            while (got < nu && (fx >> xv)) X.set(got++) = applyeps * xv;
            if (got != nu) { std::cerr << "FATAL: --apply-step: " << got << " values for " << nu << " unknowns\n"; MPI_Finalize(); return 1; }
            int conte = 0;
            syst.get_space().xx_to_vars_variable_domains(&syst, X, conte);
            syst.xx_to_vars_delta(X, conte);
            if (rank == 0) std::cout << "#  --apply-step: var -= " << applyeps << " x (" << applystep << ", " << nu << " values)\n";
        }
#endif
        if (donewton) {
            const char* fnm[6]  = {"PS", "PH", "QF", "BR", "BT", "QB"};
            const int   fcnt[6] = {NCE, NCE, NCE, NCE, NSE, NCO};
            const double fg0[6] = {-1.0, nexp - 1.0, 0.0, 1.0, nexp, 0.0};
            const double rm = t.pts[0][0].r;
            const int irb = nrow - (12 * ntheta - 6);
            int gb[6]; { int a = 0; for (int q = 0; q < 6; q++) { gb[q] = a; a += fcnt[q]; } }
            emit("FJPN_r_match", rm);
            emit("FJPN_nexp", nexp);
            emit("FJPN_inner_row_begin", irb);

            // the relative C1 (and C0) diagnostic, read off a residual vector
            auto report = [&](const char* tag, const Kadath::Array<double>& b) {
                if (rank != 0) return;
                std::cout << "#  " << tag
                          << "   fld  |C0 resid|     |C1 resid|     rel C1\n";
                for (int q = 0; q < 6; q++) {
                    const int r0 = irb + 2 * gb[q];
                    double n0 = 0.0, n1 = 0.0, den = 0.0;
                    for (int j = 0; j < fcnt[q]; j++) {
                        n0 = std::max(n0, std::fabs(b(r0 + j)));
                        n1 = std::max(n1, std::fabs(b(r0 + fcnt[q] + j)));
                        // |G_j * dr(r^{g0})| at r_m -- zero for g0 = 0 and for
                        // the three fields whose amplitude vanishes at J = 0,
                        // and those are reported UNDEFINED rather than as 0.
                        den = std::max(den, std::fabs(matchv[gb[q] + j] * fg0[q]
                                                      * std::pow(rm, fg0[q] - 1.0)));
                    }
                    char line[160];
                    if (den > 0.0)
                        std::snprintf(line, sizeof line,
                                      "%-6s %-3s  %-14.6e %-14.6e %.6e",
                                      tag, fnm[q], n0, n1, n1 / den);
                    else
                        std::snprintf(line, sizeof line,
                                      "%-6s %-3s  %-14.6e %-14.6e UNDEFINED (G dr(r^g0) = 0)",
                                      tag, fnm[q], n0, n1);
                    std::cout << "#  " << line << "\n";
                    emit(std::string("FJPN_") + tag + "_C0_" + fnm[q], n0);
                    emit(std::string("FJPN_") + tag + "_C1_" + fnm[q], n1);
                    if (den > 0.0)
                        emit(std::string("FJPN_") + tag + "_rel_" + fnm[q], n1 / den);
                }
            };
            report("pre", bb);

            // ⚠ THE FIELDS ARE COPIED, not re-read.  do_newton updates the
            // registered Scalars in place, so "did it move" has no answer
            // unless the seed is held somewhere the solve cannot reach.
            Scalar PS0(PS), PH0(PH), QF0(QF), BR0(BR), BT0(BT), QB0(QB);
            std::vector<double> G0(matchv);

            double err = 0.0;
            bool ok = false;
            int it = 0;
            bool threw = false;
            try {
                for (it = 0; it < newtonmax && !ok; it++) {
#ifdef TRUMPET_BULK2
                    const auto t_nw0 = std::chrono::steady_clock::now();
#endif
#ifdef TRUMPET_BULK2
                    ok = stageBlsq ? app_lsq(syst, newtonprec, err, it, rank)
                                   : lsolve.empty() ? syst.do_newton(newtonprec, err) : app_newton(syst, lsolve, newtonprec, err, it, rank);
#else
                    ok = syst.do_newton(newtonprec, err);
#endif
#ifdef TRUMPET_BULK2
                    if (!solveout.empty()) {     // ⚠ ROUND 348: the residual after this step (rows in Kadath's order)
                        const Kadath::Array<double> rr(syst.sec_member());
                        if (rank == 0) {
                            std::ofstream fo(solveout + ".res" + std::to_string(it));
                            fo << std::setprecision(17);
                            for (int r = 0; r < rr.get_size(0); r++) fo << rr(r) << "\n";
                        }
                        if (sbshared && rank == 0) sbshared->write_sb(solveout + ".sb" + std::to_string(it));   // round 349
                        if (hzshared && rank == 0)
                            std::cout << "#  solve: after step " << it << " max|residual| " << std::setprecision(6)
                                      << max(fabs(rr)) << ", x_H change at the last rebuild " << hzshared->drH << "\n";
                    }
                    {
                        const double tn = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_nw0).count();
                        emit("FJPT_newton_step_s_" + std::to_string(it), tn);
                        if (rank == 0) std::cout << "#  timing: newton step " << it << " (do_newton, whole call) " << tn << " s\n";
                    }
#endif
                    emit("FJPN_err_" + std::to_string(it), err);
                    if (rank == 0)
                        std::cout << "#  newton step " << it
                                  << "  max|resid| = " << std::setprecision(10)
                                  << err << (ok ? "   (converged)" : "") << "\n";
                }
            } catch (const std::exception& e) {
                threw = true;
                if (rank == 0)
                    std::cerr << "FATAL in do_newton: " << e.what() << "\n";
            }
#ifdef TRUMPET_BULK2
            if (probekmin >= 0 && !threw) {        // round 352: the double-root probe (the state left at k*)
                if (lsolve.empty() || stageBlsq) { std::cerr << "FATAL: --probe-after needs --lsolve (and not --stageB-lsq)\n"; return 1; }
                app_probe(syst, probekmin, probeout, rank);
            }
#endif
            emit("FJPN_threw", threw ? 1.0 : 0.0);
            emit("FJPN_ok", ok ? 1.0 : 0.0);
            emit("FJPN_iters", it);
#ifdef TRUMPET_BULK2
            if (!solveout.empty() && rank == 0) {      // ⚠ ROUND 348: the solved state
                std::ofstream ff(solveout + ".fields");
                ff << "# field values after the Newton solve, by --solve-out\n";
                ff << "fields PS PH QF BR BT QB\n";
                ff << std::setprecision(17);
                const Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
                // ⚠ ROUND 357: under --pv2 the full fields are the reconstructions (the PS PH BR Scalars still hold the seed);
                // the remainders PU PF PB are written to PREFIX.rem
                std::vector<std::unique_ptr<Scalar>> rec;
                if (pv2on) {
                    const char* rn[3] = {"RPS", "RPH", "RBR"};
                    const int at[3] = {0, 1, 3};
                    for (int k = 0; k < 3; k++) {
                        rec.emplace_back(new Scalar(space));
                        rec.back()->annule_hard();
                        for (int d = 0; d <= dtop; d++) {
                            const Kadath::Val_domain& v = syst.give_val_def_scalar_domain(rn[k], d);
                            Index ix(space.get_domain(d)->get_nbr_points());
                            (void)v(ix);
                            rec.back()->set_domain(d) = v;
                        }
                        fp[at[k]] = rec.back().get();
                    }
                    std::ofstream fr(solveout + ".rem");
                    fr << "# remainders after the Newton solve (--pv2)\nfields PU PF QF PB BT QB\n" << std::setprecision(17);
                    const Scalar* rp[6] = {pv2rem[0], pv2rem[1], &QF, pv2rem[2], &BT, &QB};
                    for (int d = 0; d <= dtop; d++) {
                        Index ix(space.get_domain(d)->get_nbr_points());
                        do {
                            fr << "val " << d << " " << ix(0) << " " << ix(1) << " " << t.pts[d][ix(0)].r << " "
                               << space.get_domain(d)->get_coloc(2)(ix(1));
                            for (int q = 0; q < 6; q++) fr << " " << (*rp[q])(d)(ix);
                            fr << "\n";
                        } while (ix.inc());
                    }
                }
                for (int d = 0; d <= dtop; d++) {
                    Index ix(space.get_domain(d)->get_nbr_points());
                    do {
                        ff << "val " << d << " " << ix(0) << " " << ix(1) << " " << t.pts[d][ix(0)].r << " "
                           << space.get_domain(d)->get_coloc(2)(ix(1));
                        for (int q = 0; q < 6; q++) ff << " " << (*fp[q])(d)(ix);
                        ff << "\n";
                    } while (ix.inc());
                }
                if (sbshared) sbshared->write_sb(solveout + ".sb");   // round 349: u, u0, and the Kadath scalar (y)
                if (hzshared) {
                    std::ofstream fh(solveout + ".hz");
                    fh << std::setprecision(17);
                    for (int m = 0; m < hzshared->NTH; m++) fh << hzshared->th[m] << " " << hzshared->rH[m] << "\n";
                }
                std::cout << "#  --solve-out: " << solveout << ".{fields,sb,hz,res*}\n";
            }
            if (hzshared && rank == 0) {
                std::cout << "#  --horizon-live cost: " << hzshared->nbuild << " rebuilds " << hzshared->tbuild << " s; "
                          << hzshared->nder << " derivative evaluations " << hzshared->tder << " s; " << hzshared->ncall
                          << " row calls; r_H spread " << hzshared->xHspread << "; max |x_H change| per rebuild:";
                for (double d : hzshared->drHhist) std::cout << " " << d;
                std::cout << "\n";
                emit("FJPH_nbuild", hzshared->nbuild);
                emit("FJPH_tbuild", hzshared->tbuild);
                emit("FJPH_nder", hzshared->nder);
                emit("FJPH_tder", hzshared->tder);
            }
            if (kbphi && rank == 0) {
                std::cout << "#  --komar-betaphi cost: " << kbphi->ncall << " evaluations " << kbphi->tcost << " s\n";
                emit("FJPK_tcost", kbphi->tcost);
            }
#endif

            emit("FJPN_err", err);
            if (threw) { MPI_Finalize(); return 17; }

            Kadath::Array<double> b2(syst.sec_member());
            report("post", b2);

            // ---- THE STEP.  Per field, max |dF| and max |dF| / max |F|, over
            // the probed domains only -- the compact domain's r = infinity node
            // is included because that is where the outer rows live.
            const Scalar* f0[6] = {&PS0, &PH0, &QF0, &BR0, &BT0, &QB0};
            const Scalar* f1[6] = {&PS,  &PH,  &QF,  &BR,  &BT,  &QB};
            if (rank == 0)
                std::cout << "#  step   fld  max|dF|        max|F|         "
                             "rel            worst at (dom,ir,ith)\n";
            for (int q = 0; q < 6; q++) {
                double dm = 0.0, fm = 0.0;
                int wd = -1, wr = -1, wt = -1;
                for (int d = 0; d <= dtop; d++) {
                    Index ix(space.get_domain(d)->get_nbr_points());
                    do {
                        const double a = (*f0[q])(d)(ix), b = (*f1[q])(d)(ix);
                        if (!std::isfinite(a) || !std::isfinite(b)) continue;
                        fm = std::max(fm, std::fabs(a));
                        if (std::fabs(b - a) > dm) {
                            dm = std::fabs(b - a); wd = d; wr = ix(0); wt = ix(1);
                        }
                    } while (ix.inc());
                }
                emit(std::string("FJPN_dmax_") + fnm[q], dm);
                emit(std::string("FJPN_fmax_") + fnm[q], fm);
                emit(std::string("FJPN_drel_") + fnm[q], fm > 0.0 ? dm / fm : 0.0);
                if (rank == 0) {
                    char line[200];
                    std::snprintf(line, sizeof line,
                                  "%-3s  %-14.6e %-14.6e %-14.6e (%d,%d,%d)",
                                  fnm[q], dm, fm, fm > 0.0 ? dm / fm : 0.0, wd, wr, wt);
                    std::cout << "#  step   " << line << "\n";
                }
            }
            // ---- THE AMPLITUDES.  These are the six leading unknowns, and a
            // step that is physics moves them by O(alpha) too.
            if (rank == 0)
                std::cout << "#  ampl   fld  max|dG|        max|G0|        rel\n";
            for (int q = 0; q < 6; q++) {
                double dm = 0.0, gm = 0.0;
                for (int j = 0; j < fcnt[q]; j++) {
                    dm = std::max(dm, std::fabs(matchv[gb[q] + j] - G0[gb[q] + j]));
                    gm = std::max(gm, std::fabs(G0[gb[q] + j]));
                }
                emit(std::string("FJPN_dG_") + fnm[q], dm);
                emit(std::string("FJPN_G0_") + fnm[q], gm);
                emit(std::string("FJPN_dGrel_") + fnm[q], gm > 0.0 ? dm / gm : 0.0);
                if (rank == 0) {
                    char line[160];
                    std::snprintf(line, sizeof line, "%-3s  %-14.6e %-14.6e %-14.6e",
                                  fnm[q], dm, gm, gm > 0.0 ? dm / gm : 0.0);
                    std::cout << "#  ampl   " << line << "\n";
                }
            }
            if (rank == 0 && !newtonfields.empty()) {
                std::ofstream nf(newtonfields);
                nf << "# fields AFTER --newton\n";
                nf << "fields PS PH QF BR BT QB\n";
                nf << std::setprecision(17);
                for (int d = 0; d <= dtop; d++) {
                    Index ix(space.get_domain(d)->get_nbr_points());
                    do {
                        nf << "val " << d << " " << ix(0) << " " << ix(1)
                           << " " << t.pts[d][ix(0)].r
                           << " " << space.get_domain(d)->get_coloc(2)(ix(1));
                        for (int q = 0; q < 6; q++) nf << " " << (*f1[q])(d)(ix);
                        nf << "\n";
                    } while (ix.inc());
                }
                nf << "# amplitudes G, in registration order PS PH QF BR BT QB\n";
                for (int g = 0; g < NG; g++)
                    nf << "amp " << g << " " << matchv[g] << " " << G0[g] << "\n";
                std::cout << "# post-Newton fields written to " << newtonfields << "\n";
            }
        }
    }

#ifdef TRUMPET_BULK2
    if (pv2on) {        // ⚠ ROUND 357: the battery below reads the full-field bulk defs, which --pv2 does not register
        if (rank == 0) std::cout << "#  --pv2: the full-field diagnostic battery is skipped\n";
        MPI_Finalize();
        return 0;
    }
#endif
    // ---- --tail-readout: read the 1/r coefficients at the r = infinity node
    if (tailout) {
        const char* tn[4] = {"TAILPS", "TAILPH", "TAILPHP", "TAILQF"};
        const Kadath::Domain* dm = space.get_domain(dtop);
        const int nr = dm->get_nbr_points()(0);
        if (rank == 0)
            std::cout << "#  tail   def        theta      1/r coefficient\n";
        for (int q = 0; q < 4; q++) {
            const Val_domain& v =
                syst.give_val_def_scalar_domain(tn[q], dtop);
            Index ix(dm->get_nbr_points());
            double mx = 0.0;
            do {
                if (ix(0) != nr - 1) continue;       // the r = infinity node
                const double x = v(ix);
                mx = std::max(mx, std::fabs(x));
                if (rank == 0) {
                    char line[120];
                    std::snprintf(line, sizeof line, "%-10s %-10.6f %+.10e",
                                  tn[q], dm->get_coloc(2)(ix(1)), x);
                    std::cout << "#  tail   " << line << "\n";
                }
            } while (ix.inc());
            emit(std::string("FJP_tail_") + tn[q], mx);
        }
    }

    // ---- --dump-defs FILE: every sub-def's value at every collocation point.
    // The bisection instrument (round 126).  Written from Kadath so the
    // comparison against the emitter's sympy twins happens offline, in one
    // place, in topological order.
    //
    // ⚠ FETCHING IS NOT READING (round 108).  give_val_def_scalar_domain alone
    // forces nothing; the value only exists once operator()(Index) has been
    // called, which the write below does for every point.
    if (!defsout.empty() && rank == 0) {
        std::ofstream df(defsout);
        df << "# sub-def values written by finiteJ_probe --dump-defs\n";
        df << std::setprecision(17);
        for (const char* nm : Trumpet::finiteJ_names()) {
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v = syst.give_val_def_scalar_domain(nm, d);
                Index idx(space.get_domain(d)->get_nbr_points());
                do {
                    df << "def " << nm << ' ' << d << ' ' << idx(0) << ' '
                       << idx(1) << ' ' << v(idx) << '\n';
                } while (idx.inc());
            }
        }
        std::cout << "# sub-def values written to " << defsout << "\n";
    }

    // ---- THE CONTROL.  Every sum re-expressed with its operands read first.
    if (maxdefs < 0) {
        double readchk = 0.0;
        try {
            readchk = Trumpet::finiteJ_check(syst, space, 0, dtop);
            if (rank == 0)
                std::cout << "# read-state contract kept; worst re-expression "
                             "difference " << readchk << "\n";
        } catch (const std::exception& ex) {
            readchk = 1.0;
            if (rank == 0)
                std::cout << "# read-state contract BROKEN: " << ex.what()
                          << "\n";
        }
        emit("FJP_readcheck", readchk);
    }

    if (rank == 0)
        std::cout << "# all six defs registered\n";

#ifdef TRUMPET_CHI_UNKNOWN
    // ---- THE CH SEED, AND THE J = 0 CONTROL ------------------------------
    // ⚠ THE SEED IS KADATH'S OWN EVALUATION OF THE PRODUCT, not a second
    // transcription of it.  D0048 is the product the emission already builds, so
    // reading it and writing it into CH makes the seed consistent by
    // construction -- and that is exactly what lets ECHI's residual be a
    // CONTROL rather than a tautology: before the plant it must equal the
    // product's own magnitude, after it must be at the truncation.  Both are
    // printed.  If the "after" number is not at the truncation then CH's basis,
    // its registration, or the emitted ECHI text disagree with the product, and
    // nothing downstream is worth building.
    //
    // ⚠ Round 108: FETCHING A Val_domain IS NOT READING IT.  operator()(Index)
    // is what forces configuration space, so the loop indexes every point.
    if (maxdefs < 0) {
        double before = 0.0, after = 0.0, prodmax = 0.0;
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& ve = syst.give_val_def_scalar_domain("ECHI", d);
            Index ix(space.get_domain(d)->get_nbr_points());
            do {
                const double x = ve(ix);
                before = std::max(before, std::isfinite(x) ? std::fabs(x) : 1e300);
            } while (ix.inc());
        }
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& vp = syst.give_val_def_scalar_domain("D0048", d);
            Val_domain& vc = CH.set_domain(d);
            Index ix(space.get_domain(d)->get_nbr_points());
            do {
                const double x = vp(ix);
                vc.set(ix) = std::isfinite(x) ? x : 0.0;
                prodmax = std::max(prodmax, std::isfinite(x) ? std::fabs(x) : 0.0);
            } while (ix.inc());
        }
        CH.std_base();
        // ⚠⚠ WITHOUT THIS THE RE-PLANT IS A NO-OP, and round 263 shipped it as
        // one: max|ECHI| came back identical to ten digits before and after,
        // which I recorded as "a cached read".  It is not a cache.  add_var
        // registers CH as an unknown and the system holds its own Term_eq COPY
        // of it, so writing into the Scalar afterwards changes nothing the
        // equations can see.  vars_to_terms() is the documented sync --
        // "copies the various unknowns into their Term_eq counterparts"
        // (system_of_eqs.hpp:1236).
        // ⚠ AND THIS IS THE SEED FIX RESEARCH ROUND 557 RULED.  This block runs
        // AFTER xx_to_vars_delta, so D0048 here is the product on THE STATE, not
        // on the backbone -- CH starts 60% closer and no chain spends its first
        // iterations re-discovering the seed.
        syst.vars_to_terms();
        // ⚠ DIRECT DIFF, not through ECHI.  Separates "the plant did not take"
        // from "the def read is cached": this compares the two Val_domains
        // itself, so it cannot be answered by a stale ECHI.
        {
            double direct = 0.0, chmax = 0.0;
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& vp = syst.give_val_def_scalar_domain("D0048", d);
                const Val_domain& vc = CH(d);
                Index ix(space.get_domain(d)->get_nbr_points());
                do {
                    const double a = vc(ix), b2 = vp(ix);
                    if (std::isfinite(a)) chmax = std::max(chmax, std::fabs(a));
                    if (std::isfinite(a) && std::isfinite(b2))
                        direct = std::max(direct, std::fabs(a - b2));
                } while (ix.inc());
            }
            if (rank == 0)
                std::cout << "#  ⚠ DIRECT max|CH - D0048| after the plant = "
                          << direct << "   max|CH| = " << chmax << "\n";
            emit("FJP_chi_direct_after", direct);
        }
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& ve = syst.give_val_def_scalar_domain("ECHI", d);
            Index ix(space.get_domain(d)->get_nbr_points());
            do {
                const double x = ve(ix);
                after = std::max(after, std::isfinite(x) ? std::fabs(x) : 1e300);
            } while (ix.inc());
        }
        if (rank == 0) {
            std::cout << "#  --chi-unknown: max|D0048| (Kadath's own product) = "
                      << std::setprecision(10) << prodmax << "\n";
            std::cout << "#  ⚠ J=0 CONTROL  max|ECHI| = max|CH - D0048| = "
                      << before << "   relative " << (prodmax > 0.0
                          ? before / prodmax : -1.0)
                      << "\n     (CH seeded from the INDEPENDENT closed form"
                         " -(PS/PH) BR (W/r); this is the two evaluations"
                         " against each other, and it can fail)\n";
            std::cout << "#  ⚠ AFTER re-planting CH from D0048 ON THE STATE"
                         " (the round-557 seed fix), max|ECHI| = " << after
                      << "   relative " << (prodmax > 0.0 ? after / prodmax
                                            : -1.0)
                      << "\n     (at J = 0 this must fall to the truncation;"
                         " at finite J it is the seed CH now starts from)\n";
        }
        emit("FJP_chi_prodmax", prodmax);
        emit("FJP_chi_echi_before", before);
        emit("FJP_chi_echi_after", after);
        emit("FJP_chi_echi_rel", prodmax > 0.0 ? after / prodmax : -1.0);
    }
#endif

    std::vector<std::string> extra_names;
    // ⚠ The read has to INDEX the Val_domain, not just fetch the reference:
    // operator()(Index) is what forces configuration space.  A fetch alone
    // leaves the def in whatever space it was built in, which is why the first
    // version of this probe found no trigger.
    {
        const int dR = (dtop >= 1) ? 1 : 0;
        auto peek = [&](const char* nm) {
            const Val_domain& v = syst.give_val_def_scalar_domain(nm, dR);
            Index iq(space.get_domain(dR)->get_nbr_points());
            (void)v(iq);
        };
        if (readall)
            for (int si = 0; si < nsub; si++) peek(SUB[si].name);
        for (const auto& nm : readbefore) peek(nm.c_str());
    }
    if (extra_early)
        for (const auto& x : extra) {
            const std::string nm = x.substr(0, x.find(' '));
            try {
                syst.add_def(x.c_str());
                extra_names.push_back(nm);
            } catch (const std::exception& ex) {
                std::cout << "#   extra " << nm << " THREW " << ex.what() << "\n";
            }
        }

    // ---- SUB-DEF LOCALISATION (research round 301 item 1) -----------------
    // Equation-level residuals are the wrong granularity.  Every sub-def is
    // reported AT ONE POINT so the same quantity can be evaluated through sympy
    // on the same seed and the FIRST disagreement found.
    {
        const int dP = (dtop >= 1) ? 1 : 0, iP = 3, jP = 2;
        const Kadath::Domain* dm = space.get_domain(dP);
        Index ix(dm->get_nbr_points());
        for (int k = 0; k < iP + jP * dm->get_nbr_points()(0); k++) ix.inc();
        emit("FJP_pt_dom", dP);
        emit("FJP_pt_r", t.pts[dP][iP].r);
        emit("FJP_pt_R", t.pts[dP][iP].Rr * t.pts[dP][iP].r);
        emit("FJP_pt_W", t.pts[dP][iP].W);
        emit("FJP_pt_th", dm->get_coloc(2)(jP));
        if (!clean)
        for (const char* nm : {"P1", "P2", "P3", "P4", "P5", "P6", "P7",
                               "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7",
                               "Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7",
                               "Z8", "Z9", "Y1", "Y2", "Y3", "Y4", "Y5",
                               "Z10", "Z11", "L1", "L2", "L3", "L4", "L5"})
            emit(std::string("FJP_val_") + nm,
                 syst.give_val_def_scalar_domain(nm, dP)(ix));
        for (int si = 0; si < nsub; si++)
            emit(std::string("FJP_val_") + SUB[si].name,
                 syst.give_val_def_scalar_domain(SUB[si].name, dP)(ix));
        if (maxdefs < 0)
            for (const char* nm : Trumpet::finiteJ_eq_names())
                emit(std::string("FJP_val_") + nm,
                     syst.give_val_def_scalar_domain(nm, dP)(ix));
        for (const auto& nm : extra_names)
            emit(std::string("FJP_extra_") + nm,
                 syst.give_val_def_scalar_domain(nm.c_str(), dP)(ix));
        if (!extra_early) {
            for (const auto& x : extra) {
                const std::string nm = x.substr(0, x.find(' '));
                try {
                    syst.add_def(x.c_str());
                } catch (const std::exception& ex) {
                    std::cout << "#   extra " << nm << " THREW " << ex.what()
                              << "\n";
                    continue;
                }
                emit(std::string("FJP_extra_") + nm,
                     syst.give_val_def_scalar_domain(nm.c_str(), dP)(ix));
            }
        }
    }

    // ⚠ Split AXIS from INTERIOR.  The cot(theta) construction is only valid
    // on an operand that vanishes on the axis; if the failures sit at
    // idx(1) == 0 that is the cause, and if they are spread it is not.
    double worst = 0.0, worst_int = 0.0;
    // ⚠ --dump-eqvals writes the residual at EVERY collocation point, with its
    // r and theta, so the verdict can be a per-mode norm.  Opened before the
    // loop and written inside it, reusing the same give_val_def_scalar_domain
    // the max readout uses -- one evaluation, two readouts, no chance of the
    // dump and the printed max being different objects.
    std::ofstream eqf;
    if (!g_eqfn_groups_out.empty() && rank == 0) {      // research round 1342 (measurement): EQFN's source groups, nodal
        std::ofstream gf(g_eqfn_groups_out);
        gf << "# EQFN source groups (nodal): G name d i j r theta value\n" << std::setprecision(17);
        for (const char* gn : {"D0354", "D0359", "D0366", "D0376", "D0380", "D0353", "D0383", "LHSQ"})
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v = syst.give_val_def_scalar_domain(gn, d);
                Index idx(space.get_domain(d)->get_nbr_points());
                do {
                    gf << "G " << gn << " " << d << " " << idx(0) << " " << idx(1) << " " << t.pts[d][idx(0)].r << " "
                       << space.get_domain(d)->get_coloc(2)(idx(1)) << " " << v(idx) << "\n";
                } while (idx.inc());
            }
        std::cout << "# EQFN source groups written to " << g_eqfn_groups_out << "\n";
    }
    if (!eqvalsout.empty() && rank == 0) {
        eqf.open(eqvalsout);
        eqf << "# equation residuals written by finiteJ_probe --dump-eqvals\n";
        eqf << "version 1\nntheta " << ntheta << "\ndtop " << dtop << "\n";
        eqf << std::setprecision(17);
    }
    std::cout << "#   equation      max|E| axis     max|E| interior\n";
    for (const char* ename : Trumpet::finiteJ_eq_names()) {
        if (maxdefs >= 0) break;
        double mx = 0.0, mxi = 0.0;
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& v = syst.give_val_def_scalar_domain(ename, d);
            const int nth = space.get_domain(d)->get_nbr_points()(1);
            Index idx(space.get_domain(d)->get_nbr_points());
            do {
                const double x = v(idx);
                const double a = std::isfinite(x) ? std::fabs(x) : 1e300;
                mx = std::max(mx, a);
                if (idx(1) != 0 && idx(1) != nth - 1)
                    mxi = std::max(mxi, a);
                if (eqf.is_open())
                    eqf << "E " << ename << " " << d << " " << idx(0) << " "
                        << idx(1) << " " << t.pts[d][idx(0)].r << " "
                        << space.get_domain(d)->get_coloc(2)(idx(1)) << " "
                        << x << "\n";
            } while (idx.inc());
        }
        std::cout << "#   " << std::left << std::setw(13) << ename
                  << std::setprecision(4) << std::setw(16) << mx << mxi << "\n";
        // per-domain, so the floor can be LOCALISED rather than attributed to
        // "the discretisation" as a whole
        for (int d = 0; d <= dtop; d++) {
            const Val_domain& v = syst.give_val_def_scalar_domain(ename, d);
            double md = 0.0;
            Index jd(space.get_domain(d)->get_nbr_points());
            do {
                const double x = v(jd);
                md = std::max(md, std::isfinite(x) ? std::fabs(x) : 1e300);
            } while (jd.inc());
            emit(std::string("FJP_") + ename + "_d" + std::to_string(d), md);
        }
        emit(std::string("FJP_") + ename, mx);
        emit(std::string("FJP_int_") + ename, mxi);
        worst = std::max(worst, mx);
        worst_int = std::max(worst_int, mxi);
    }
    // ---- --extra-def names, on the SAME grid and through the SAME writer ----
    // ⚠ Why this exists (round 259): the five terms of ESIG are internal
    // definitions (D0286, D0293, D0303, D0306, D0311, whose sum is D0312 =
    // ESIG).  Registering them as extras and dumping them here means the term
    // split is the EQUATION'S OWN split, evaluated by Kadath's own operators on
    // the same collocation points as the residual -- not a re-derivation in
    // python that would have to be trusted separately.  The sum of the parts is
    // then checkable against the whole, pointwise, from one run.
    // ⚠ Round 236: every extra name is echoed with its max, so a name that
    // resolved to nothing is an error and not a clean zero.
    if (eqf.is_open())
        for (const auto& nm : extra_names) {
            double mx = 0.0;
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v =
                    syst.give_val_def_scalar_domain(nm.c_str(), d);
                Index idx(space.get_domain(d)->get_nbr_points());
                do {
                    const double x = v(idx);
                    mx = std::max(mx, std::isfinite(x) ? std::fabs(x) : 1e300);
                    eqf << "D " << nm << " " << d << " " << idx(0) << " "
                        << idx(1) << " " << t.pts[d][idx(0)].r << " "
                        << space.get_domain(d)->get_coloc(2)(idx(1)) << " "
                        << x << "\n";
                } while (idx.inc());
            }
            std::cout << "#   --dump-eqvals extra " << std::left
                      << std::setw(10) << nm << " max|D| = "
                      << std::setprecision(6) << mx << "\n";
        }

    emit("FJP_worst_interior", worst_int);
    emit("FJP_worst", worst);

    // ---- A1: did the manufactured fields actually go IN? -------------------
    // ⚠ Separates "the data never arrived" from "the formulas disagree".  Read
    // back through the same operator()(Index) that forces configuration space,
    // because FETCHING IS NOT READING (round 108).
    if (!mandata.empty()) {
        emit("FJP_man_installed", static_cast<double>(man_installed));
        emit("FJP_man_missing", static_cast<double>(man_missing));
        const char* fnm[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};
        Scalar* fp[6] = {&PS, &PH, &QF, &BR, &BT, &QB};
        double fworst = 0.0;
        for (int q = 0; q < 6; q++) {
            double mx = 0.0;
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v = (*fp[q])(d);
                Index idx(space.get_domain(d)->get_nbr_points());
                do {
                    auto it = mandata.find(static_cast<long long>(d) * 100000LL
                                           + static_cast<long long>(idx(0)) * 1000LL
                                           + idx(1));
                    if (it == mandata.end() || it->second.size() < 6) continue;
                    const double want = it->second[q];
                    if (!std::isfinite(want)) continue;
                    mx = std::max(mx, std::fabs(v(idx) - want));
                } while (idx.inc());
            }
            emit(std::string("FJP_manfield_") + fnm[q], mx);
            fworst = std::max(fworst, mx);
        }
        emit("FJP_manfield_worst", fworst);
    }

    // ---- A1: Kadath's residual against the exact manufactured source -------
    if (!mandata.empty() && maxdefs < 0) {
        std::cout << "#\n#   A1: |E_kadath - E_exact| on the manufactured "
                     "fields\n";
        std::cout << "#   equation      max abs          max abs (interior)   "
                     "points\n";
        double wa = 0.0, wi = 0.0;
        for (size_t q = 0; q < maneqs.size(); q++) {
            const std::string& ename = maneqs[q];
            double mx = 0.0, mxi = 0.0;
            long npt = 0, nskip = 0;
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v =
                    syst.give_val_def_scalar_domain(ename.c_str(), d);
                const int nth = space.get_domain(d)->get_nbr_points()(1);
                Index idx(space.get_domain(d)->get_nbr_points());
                do {
                    auto it = mandata.find(static_cast<long long>(d) * 100000LL
                                           + static_cast<long long>(idx(0)) * 1000LL
                                           + idx(1));
                    if (it == mandata.end()
                        || it->second.size() < manfields.size() + maneqs.size()) {
                        nskip++;
                        continue;
                    }
                    const double ex = it->second[manfields.size() + q];
                    const double got = v(idx);
                    // ⚠ a source the generator recorded as non-finite is the
                    // emitted system being singular at that point, not a
                    // missing datum: counted, never silently averaged in.
                    if (!std::isfinite(ex) || !std::isfinite(got)) { nskip++; continue; }
                    const double a = std::fabs(got - ex);
                    mx = std::max(mx, a);
                    if (idx(1) != 0 && idx(1) != nth - 1) mxi = std::max(mxi, a);
                    npt++;
                } while (idx.inc());
            }
            std::cout << "#   " << std::left << std::setw(13) << ename
                      << std::setprecision(6) << std::setw(17) << mx
                      << std::setw(21) << mxi
                      << npt << " used, " << nskip << " skipped\n";
            for (int d = 0; d <= dtop; d++) {
                const Val_domain& v =
                    syst.give_val_def_scalar_domain(ename.c_str(), d);
                double md = 0.0;
                Index jd(space.get_domain(d)->get_nbr_points());
                do {
                    auto it = mandata.find(static_cast<long long>(d) * 100000LL
                                           + static_cast<long long>(jd(0)) * 1000LL
                                           + jd(1));
                    if (it == mandata.end()
                        || it->second.size() < manfields.size() + maneqs.size())
                        continue;
                    const double ex = it->second[manfields.size() + q];
                    const double got = v(jd);
                    if (!std::isfinite(ex) || !std::isfinite(got)) continue;
                    md = std::max(md, std::fabs(got - ex));
                } while (jd.inc());
                emit(std::string("FJP_man_") + ename + "_d" + std::to_string(d), md);
            }
            emit(std::string("FJP_man_") + ename, mx);
            emit(std::string("FJP_manint_") + ename, mxi);
            emit(std::string("FJP_manskip_") + ename, static_cast<double>(nskip));
            wa = std::max(wa, mx);
            wi = std::max(wi, mxi);
        }
        emit("FJP_man_worst", wa);
        emit("FJP_man_worst_interior", wi);
    }

    MPI_Finalize();
    return 0;
}
