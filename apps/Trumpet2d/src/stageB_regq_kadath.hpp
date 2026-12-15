// CODE ROUND 463 (research rounds 1377 / 1378, SOLVER_S10; side build, DEFAULT OFF behind --regq): the Kadath adapter of stageB_regq.hpp.
// One shared evaluator (RQShared) read by 100 Eq_int rows (Ope_rq): the six fields' d2 Term_eqs are decoded into their Chebyshev x theta
// coefficient arrays (values and every derivative lane), the regularized block is evaluated in __float128 (stageB_regq.hpp), and each lane
// is the contraction of the source's 36-jet gradient (at every quadrature point and, as a series, at z = 0) with the lane's jets.  The value
// level is recomputed when the field coefficients change (fingerprint), the gradient once per state when a lane first appears, the lane
// results per lane fingerprint.  RQ_DUMP=FILE (rank 0): the rows, endpoints, lower jets and the decoded coefficients at every new state.
#pragma once
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mpi.h>
#include "stageB_regq.hpp"

namespace rq {
inline const Kadath::Val_domain& vdq(const Kadath::Tensor& T, int dom)
{
    const Kadath::Array<int> ind(T.indices(0));
    return T(ind)(dom);
}
static const char* RQF[6] = {"PS", "PH", "QF", "BR", "BT", "QB"};

struct RQShared {
    const Kadath::System_of_eqs* sys = nullptr;
    int dom = 2;
    Block B;
    std::vector<std::unique_ptr<Kadath::Ope_eq>> base;
    // state
    bool built = false, grad_ok = false;
    double fval = 0;
    Q C[6][NRAD][NTH];
    Block::Src S;
    std::vector<double> val;                                       // 100 rows
    std::vector<std::vector<double>> dval;                         // per row, per lane
    std::vector<double> fder;
    int nlanes = 0;
    long nbuild = 0, nlane_builds = 0;
    int rank = 0;
    std::vector<std::string> labels;
    void init(const Kadath::System_of_eqs* s, int d, double bface, double J, int nr = 65, int na = 64)
    {
        sys = s; dom = d;
        int ini = 0;
        MPI_Initialized(&ini);
        if (ini) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (const char* e = std::getenv("RQ_NR")) nr = std::atoi(e);     // the doubled-quadrature check (S10 item 2): RQ_NR=129 RQ_NA=128
        if (const char* e = std::getenv("RQ_NA")) na = std::atoi(e);
        B.init(bface, J, nr, na);
        for (const char* F : RQF) {
            char nrm[Kadath::LMAX];
            Kadath::trim_spaces(nrm, F);
            base.emplace_back(sys->give_ope(dom, nrm));
        }
        for (int k = 0; k < 8; k++) {
            if (k == 0) { for (int i = 0; i < 14; i++) labels.push_back("RQ k0 c" + std::to_string(i)); labels.push_back("RQ k0 end"); }
            else if (k == 1) { for (int i = 1; i < 15; i++) labels.push_back("RQ k1 c" + std::to_string(i)); }
            else if (k <= 6) { for (int i = 0; i < 13; i++) labels.push_back("RQ k" + std::to_string(k) + " c" + std::to_string(i)); labels.push_back("RQ k" + std::to_string(k) + " end"); }
            else labels.push_back("RQ border k7 end");
        }
    }
    void decode(const Kadath::Val_domain& v, Q (*out)[NTH]) const
    {
        for (int i = 0; i < NRAD; i++) for (int k = 0; k < NTH; k++) out[i][k] = 0;
        if (v.check_if_zero()) return;
        v.coef();
        const Kadath::Array<double>& cf = v.get_coef_ref();
        Kadath::Index pc(sys->get_space().get_domain(dom)->get_nbr_coefs());
        for (int i = 0; i < NRAD; i++)
            for (int k = 0; k < NTH; k++) { pc.set(0) = i; pc.set(1) = k; out[i][k] = Q(cf(pc)); }
    }
    static double fpq(const Q (*c)[NRAD][NTH])
    {
        double s = 0;
        for (int f = 0; f < 6; f++) for (int i = 0; i < NRAD; i++) for (int k = 0; k < NTH; k++) s += (double)c[f][i][k] * (1.0 + 1e-3 * (f * 1000 + i * NTH + k));
        return s;
    }
    void rows_from(const Q (*Cx)[NRAD][NTH], const std::vector<Q>& F, const std::vector<Q>& g4, Block::Out& o) const
    {
        Q h[9][NH];
        B.decode_h(Cx[2], h);
        B.assemble(h, F, g4, o);
    }
    void report()
    {
        if (rank != 0) return;
        Block::Out o;
        std::vector<Q> g4(B.NA);
        for (int m = 0; m < B.NA; m++) g4[m] = S.g[m][4];
        rows_from(C, S.F, g4, o);
        Q pg[6][9];
        B.project_g(S.g, pg);
        const double b = (double)B.b;
        std::cout << std::setprecision(6) << "#  --regq (S10): state " << nbuild << ": b^2 R_k(0) = [u^4]E_q,k:";
        for (int k = 0; k < 9; k++) std::cout << " " << (double)o.R0[k] * b * b;
        std::cout << "; lower jets [u^2] k0 " << (double)pg[2][0] * b * b << " [u^3] k0 " << (double)pg[3][0] * b * b * b << "; border R_7(0) " << (double)o.rows.back() << "\n";
        if (const char* fn = std::getenv("RQ_DUMP")) {
            std::ofstream fo(fn, std::ios::app);
            fo << std::setprecision(17) << "STATE " << nbuild << "\n";
            for (size_t q = 0; q < o.rows.size(); q++) fo << "ROW " << q << " " << labels[q] << " | " << (double)o.rows[q] << "\n";
            for (int k = 0; k < 9; k++) fo << "R0 " << k << " " << (double)o.R0[k] << "\n";
            for (int j = 0; j < 6; j++) { fo << "GLOW " << j; for (int k = 0; k < 9; k++) fo << " " << (double)pg[j][k]; fo << "\n"; }
            for (int f = 0; f < 6; f++) for (int i = 0; i < NRAD; i++) { fo << "COEF " << RQF[f] << " " << i; for (int k = 0; k < NTH; k++) fo << " " << (double)C[f][i][k]; fo << "\n"; }
        }
    }
    void sync()
    {
        std::vector<Kadath::Term_eq> T;
        T.reserve(6);
        for (auto& o : base) T.push_back(o->action());
        Q Cn[6][NRAD][NTH];
        for (int f = 0; f < 6; f++) decode(vdq(T[f].get_val_t(), dom), Cn[f]);
        const double fv = fpq(Cn);
        const bool newval = !built || fv != fval;
        if (newval) {
            for (int f = 0; f < 6; f++) for (int i = 0; i < NRAD; i++) for (int k = 0; k < NTH; k++) C[f][i][k] = Cn[f][i][k];
            B.source(C, false, S);
            grad_ok = false;
            Block::Out o;
            std::vector<Q> g4(B.NA);
            for (int m = 0; m < B.NA; m++) g4[m] = S.g[m][4];
            rows_from(C, S.F, g4, o);
            val.assign(o.rows.size(), 0);
            for (size_t q = 0; q < o.rows.size(); q++) val[q] = (double)o.rows[q];
            fval = fv; built = true; nbuild++;
            nlanes = 0; fder.clear();
            report();
        }
        const int nl = T[0].has_der_t(0) ? std::max(1, T[0].get_derivative_lane_count()) : 0;
        if (nl == 0) { nlanes = 0; return; }
        // lane fingerprints
        std::vector<double> fd(nl, 0.0);
        std::vector<std::vector<int>> nz(nl, std::vector<int>(6, 0));
        static Q dC[6][NRAD][NTH];
        for (int l = 0; l < nl; l++)
            for (int f = 0; f < 6; f++)
                if (T[f].has_der_t(l)) {
                    const Kadath::Val_domain& d = vdq(T[f].get_der_t(l), dom);
                    if (d.check_if_zero()) continue;
                    nz[l][f] = 1;
                    decode(d, dC[f]);
                    for (int i = 0; i < NRAD; i++) for (int k = 0; k < NTH; k++) fd[l] += (double)dC[f][i][k] * (1.0 + 1e-3 * (f * 1000 + i * NTH + k));
                }
        if (!newval && nl == nlanes && fd == fder) return;
        dval.assign(val.size(), std::vector<double>(nl, 0.0));
        for (int l = 0; l < nl; l++) {
            bool any = false;
            for (int f = 0; f < 6; f++) any = any || nz[l][f];
            if (!any) continue;
            if (!grad_ok) { B.source(C, true, S); grad_ok = true; }
            for (int f = 0; f < 6; f++) {
                if (nz[l][f]) decode(vdq(T[f].get_der_t(l), dom), dC[f]);
                else for (int i = 0; i < NRAD; i++) for (int k = 0; k < NTH; k++) dC[f][i][k] = 0;
            }
            std::vector<Q> FL, g4L;
            B.source_lane(dC, S, FL, g4L);
            Block::Out oL;
            rows_from(dC, FL, g4L, oL);
            for (size_t q = 0; q < oL.rows.size(); q++) dval[q][l] = (double)oL.rows[q];
            nlane_builds++;
        }
        nlanes = nl; fder = fd;
    }
};

class Ope_rq : public Kadath::Ope_eq {
    RQShared* sh;
    int q;
  public:
    Ope_rq(const Kadath::System_of_eqs* s, RQShared* h, int qq) : Kadath::Ope_eq(s, h->dom, 0), sh(h), q(qq) {}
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
}  // namespace rq
