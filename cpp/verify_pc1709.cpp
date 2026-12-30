// Independent zero-dependency ISO C++17 cross-check for PC-1709.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/verify_pc1709.cpp -o /tmp/verify_pc1709
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kEuler = 0.5772156649015328606065120900824;

// Asymptotic + recurrence digamma accurate to < 1e-15 for all x > 0
double digamma_exact(double x) {
    double res = 0.0;
    while (x < 10.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    double inv = 1.0 / x;
    double inv2 = inv * inv;
    res += std::log(x) - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (1.0 / 132.0)))));
    return res;
}

double ag_t(double g) {
    if (g <= 0.0) return 1.0;
    if (g >= 1.0) return 0.0;
    const double rho_c = std::exp(-kEuler) / 4.0;
    const double psi_half = digamma_exact(0.5);
    double lo = 1e-15, hi = 1.0;
    for (int it = 0; it < 120; ++it) {
        double mid = 0.5 * (lo + hi);
        double f = std::log(1.0 / mid) - (digamma_exact(0.5 + g * rho_c / mid) - psi_half);
        if (f > 0.0) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Complete elliptic integral K(m) (parameter m = k^2 in [0, 1)) via AGM
double ellipk_agm(double m) {
    if (m >= 1.0 - 1e-15) m = 1.0 - 1e-15;
    double a = 1.0;
    double b = std::sqrt(1.0 - m);
    for (int i = 0; i < 40; ++i) {
        double an = 0.5 * (a + b);
        double bn = std::sqrt(a * b);
        a = an; b = bn;
        if (std::abs(a - b) < 1e-15 * a) break;
    }
    return 0.5 * kPi / a;
}

double g0_dwave(double wt, double d0) {
    double m = (d0 * d0) / (wt * wt + d0 * d0);
    return (2.0 / kPi) * (wt / std::sqrt(wt * wt + d0 * d0)) * ellipk_agm(m);
}

double solve_wt(double omega, double d0, double Gamma, bool unitary) {
    double wt = omega + (unitary ? 0.5 * Gamma : Gamma);
    for (int it = 0; it < 300; ++it) {
        double g0 = g0_dwave(wt, d0);
        double nxt = unitary ? (omega + Gamma / g0) : (omega + Gamma * g0);
        if (std::abs(nxt - wt) <= 1e-13 * (1.0 + wt)) return nxt;
        wt = 0.55 * wt + 0.45 * nxt;
    }
    return wt;
}

// Fixed 128-point composite Gauss-Legendre rule on [0, 1]
struct GL64 {
    std::vector<double> x, w;
    GL64() : x(128), w(128) {
        const int n = 128;
        for (int i = 0; i < n / 2; ++i) {
            double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
            double pp = 0.0;
            for (int it = 0; it < 40; ++it) {
                double p1 = 1.0, p2 = 0.0;
                for (int j = 1; j <= n; ++j) {
                    double p3 = p2; p2 = p1;
                    p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
                }
                pp = n * (z * p1 - p2) / (z * z - 1.0);
                double z1 = z;
                z = z1 - p1 / pp;
                if (std::abs(z - z1) < 1e-15) break;
            }
            x[i] = 0.5 * (1.0 - z);
            x[n - 1 - i] = 0.5 * (1.0 + z);
            double wi = 1.0 / ((1.0 - z * z) * pp * pp);
            w[i] = wi;
            w[n - 1 - i] = wi;
        }
    }
};

double dirty_swave_rhos(double g) {
    if (g == 0.0) return 1.0;
    if (std::abs(g - 1.0) < 1e-10) return 0.5 * kPi - 1.0;
    if (g < 1.0) {
        return (0.5 * kPi - (2.0 / std::sqrt(1.0 - g * g)) * std::atan(std::sqrt((1.0 - g) / (1.0 + g)))) / g;
    }
    return (0.5 * kPi - (2.0 / std::sqrt(g * g - 1.0)) * std::atanh(std::sqrt((g - 1.0) / (g + 1.0)))) / g;
}

double mckinley_feshbach_barn(double T_MeV, int Z, double A_amu, double Ed_eV) {
    const double me = 0.51099895069;
    const double u = 931.49410372;
    const double alpha = 1.0 / 137.035999177;
    const double re_fm = 2.8179403205;
    double M = A_amu * u;
    double gam = 1.0 + T_MeV / me;
    double b2 = 1.0 - 1.0 / (gam * gam);
    double b = std::sqrt(b2);
    double Tmax_eV = 1e6 * (2.0 * T_MeV * (T_MeV + 2.0 * me)) / (M + 2.0 * (T_MeV + me) + me * me / M);
    double r = Tmax_eV / Ed_eV;
    double pref = kPi * std::pow(Z * re_fm, 2.0) * (1.0 - b2) / (b2 * b2) / 100.0;
    return pref * ((r - 1.0) - b2 * std::log(r) + kPi * Z * alpha * b * (2.0 * (std::sqrt(r) - 1.0) - std::log(r)));
}

double finkelstein(double Rsq, double gamma) {
    const double e = 1.602176634e-19;
    const double hbar = 1.054571817e-34;
    double t = Rsq * e * e / (2.0 * kPi * kPi * hbar);
    if (t <= 0.0) return 1.0;
    double a = 1.0 / gamma - 0.25 * t;
    double b = std::sqrt(0.5 * t);
    if (a - b <= 0.0) return 0.0;
    double v = std::exp(gamma) * std::pow((a + b) / (a - b), -1.0 / std::sqrt(2.0 * t));
    return std::min(1.0, std::max(0.0, v));
}

// Deterministic SplitMix64 PRNG + Box-Muller normal
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = std::max(1e-15, uniform());
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

} // namespace

int main() {
    GL64 gl;
    // T1: AG values & McKinley-Feshbach
    double t1_ag_05 = ag_t(0.5);
    double t1_ag_09 = ag_t(0.9);
    double t1_ag_0995 = ag_t(0.995);
    double t1_mf_nd10 = mckinley_feshbach_barn(2.5, 60, 144.242, 10.0);
    double t1_mf_ni10 = mckinley_feshbach_barn(2.5, 28, 58.6934, 10.0);
    double t1_mf_o10  = mckinley_feshbach_barn(2.5, 8,  15.999,  10.0);

    // T2: Finkelstein & S1/S2 collapse ratio (computed from first-principles SI constants)
    const double c_light = 299792458.0;
    const double h_planck = 6.62607015e-34;
    const double hbar_si = h_planck / (2.0 * kPi);
    const double eps0_si = 8.8541878128e-12;
    const double kB_si = 1.380649e-23;
    const double wpl_cerv = 5500.0 * 100.0 * c_light * 2.0 * kPi;
    const double gamma_s1_8 = std::log(hbar_si * eps0_si * wpl_cerv * wpl_cerv * 0.195148e-5 / (kB_si * 16.5029));
    double t2_fink_s1_8 = finkelstein(0.195148 * 2000.0, gamma_s1_8);
    double s1_dth = (0.195148 / 10.2007e-4) - (0.107461 / 9.9004e-4);
    double s2_dth = (0.919805 / 39.2004e-4) - (0.076046 / 5.3996e-4);
    double t2_dth_ratio = s2_dth / s1_dth;

    // T3: SCTMA unitary & Born rho_s(0) at g=0.5 + exact dirty s-wave at g=2.0
    auto sctma_rhos_05 = [&](bool unitary) -> double {
        const double Gamma_c = std::sqrt(std::exp(1.0)) / 4.0;
        const double Gamma = 0.5 * Gamma_c;
        const int N = static_cast<int>(gl.x.size());
        auto gap_res = [&](double d0) -> double {
            double acc = 0.0;
            for (int i = 0; i < N; ++i) {
                double s = 18.0 * gl.x[i];
                double wi = 0.2 * (std::exp(s) - 1.0);
                double dw = 0.2 * std::exp(s) * 18.0 * gl.w[i];
                double wt = solve_wt(wi, d0, Gamma, unitary);
                double avg_k = 0.0;
                for (int j = 0; j < N; ++j) {
                    double t = 0.5 * kPi * gl.x[j];
                    double c2 = std::cos(t) * std::cos(t);
                    avg_k += gl.w[j] * c2 / std::sqrt(wt * wt + d0 * d0 * c2);
                }
                acc += dw * 2.0 * (avg_k - 0.5 / (wi + Gamma_c));
            }
            return acc;
        };
        double lo = 1e-4, hi = 1.0;
        for (int it = 0; it < 60; ++it) {
            double mid = 0.5 * (lo + hi);
            if (gap_res(mid) > 0.0) lo = mid; else hi = mid;
        }
        double d0 = 0.5 * (lo + hi);
        double rhos = 0.0;
        for (int i = 0; i < N; ++i) {
            double u = 12.0 * gl.x[i];
            double wi = d0 * std::sinh(u);
            double dw = d0 * std::cosh(u) * 12.0 * gl.w[i];
            double wt = solve_wt(wi, d0, Gamma, unitary);
            double avg = 0.0;
            for (int j = 0; j < N; ++j) {
                double t = 0.5 * kPi * gl.x[j];
                double c2 = std::cos(t) * std::cos(t);
                double d2c2 = d0 * d0 * c2;
                avg += gl.w[j] * d2c2 / std::pow(wt * wt + d2c2, 1.5);
            }
            rhos += dw * avg;
        }
        return rhos;
    };
    double t3_born_05 = sctma_rhos_05(false);
    double t3_unit_05 = sctma_rhos_05(true);
    double t3_swave_2 = dirty_swave_rhos(2.0);
    // Independent 64-pt GL check on dirty s-wave integral
    double sw_gl = 0.0;
    for (int i = 0; i < 64; ++i) {
        double u = 20.0 * gl.x[i];
        sw_gl += 20.0 * gl.w[i] / (std::cosh(u) * (std::cosh(u) + 2.0));
    }

    // T4: 2D Bruggeman EMT exact check + Li 2026 crossover
    double t4_brugg_p025 = 1.0 - 2.0 * 0.25;
    double t4_li_lin = (8.0 - 7.29) / 1750.0;
    double t4_li_par = std::pow(8.0 / 405.0, 2.0);

    // T5: Profiled Asimov LRT Z_prof(H1 PureAG -> H4 derived dirty-s/EK, gtilde0=2.0)
    // minimizing chi2 over g_ek > 0 on Design B (7 irradiated doses, Tc sigma=0.03),
    // plus 200,000-trial deterministic SplitMix64 LRT MC at the profiled MLE g_ek*.
    const double doses[7] = {0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.92};
    const double rs0_gt2 = dirty_swave_rhos(2.0);
    double mu1[7];
    for (int i = 0; i < 7; ++i) {
        mu1[i] = ag_t(doses[i]);
    }
    auto chi2_h4 = [&](double g_ek) -> double {
        double c2 = 0.0;
        for (int i = 0; i < 7; ++i) {
            double v = dirty_swave_rhos(2.0 * (1.0 + doses[i] / g_ek)) / rs0_gt2;
            double d = (mu1[i] - v) / 0.03;
            c2 += d * d;
        }
        return c2;
    };
    double best_c2 = 1e300;
    double best_g = 1.0;
    const int n_grid = 160;
    for (int k = 0; k < n_grid; ++k) {
        double gk = 0.05 * std::pow(200.0, static_cast<double>(k) / (n_grid - 1));
        double c2 = chi2_h4(gk);
        if (c2 < best_c2) { best_c2 = c2; best_g = gk; }
    }
    // Golden-section refinement around coarse optimum
    double lo = best_g * 0.85, hi = best_g * 1.15;
    const double phi = 0.5 * (std::sqrt(5.0) - 1.0);
    double x1 = hi - phi * (hi - lo), x2 = lo + phi * (hi - lo);
    double f1 = chi2_h4(x1), f2 = chi2_h4(x2);
    for (int it = 0; it < 80; ++it) {
        if (f1 < f2) {
            hi = x2; x2 = x1; f2 = f1;
            x1 = hi - phi * (hi - lo); f1 = chi2_h4(x1);
        } else {
            lo = x1; x1 = x2; f1 = f2;
            x2 = lo + phi * (hi - lo); f2 = chi2_h4(x2);
        }
    }
    const double gek_star = 0.5 * (lo + hi);
    const double chi2_true = chi2_h4(gek_star);
    double mu2[7];
    for (int i = 0; i < 7; ++i) {
        mu2[i] = dirty_swave_rhos(2.0 * (1.0 + doses[i] / gek_star)) / rs0_gt2;
    }
    const double Z_theory = std::sqrt(chi2_true);
    SplitMix64 rng(0x1709C0DE1709ULL);
    double sum_llr = 0.0;
    const int N_MC = 200000;
    for (int tr = 0; tr < N_MC; ++tr) {
        double llr = 0.0;
        for (int i = 0; i < 7; ++i) {
            double y = mu1[i] + 0.03 * rng.normal();
            double r1 = (y - mu1[i]) / 0.03;
            double r2 = (y - mu2[i]) / 0.03;
            llr += 0.5 * (r2 * r2 - r1 * r1);
        }
        sum_llr += llr;
    }
    double mean_llr_mc = sum_llr / N_MC;
    double Z_mc = std::sqrt(2.0 * mean_llr_mc);

    // Emit strict JSON for automated Python vs C++17 comparison
    std::cout << std::setprecision(16)
              << "{\n"
              << "  \"T1_ag_0p5\": " << t1_ag_05 << ",\n"
              << "  \"T1_ag_0p9\": " << t1_ag_09 << ",\n"
              << "  \"T1_ag_0p995\": " << t1_ag_0995 << ",\n"
              << "  \"T1_mf_Nd_10eV\": " << t1_mf_nd10 << ",\n"
              << "  \"T1_mf_Ni_10eV\": " << t1_mf_ni10 << ",\n"
              << "  \"T1_mf_O_10eV\": " << t1_mf_o10 << ",\n"
              << "  \"T2_fink_s1_8\": " << t2_fink_s1_8 << ",\n"
              << "  \"T2_s1_dTheta\": " << s1_dth << ",\n"
              << "  \"T2_s2_dTheta\": " << s2_dth << ",\n"
              << "  \"T2_dTheta_ratio\": " << t2_dth_ratio << ",\n"
              << "  \"T3_sctma_born_rhos_0p5\": " << t3_born_05 << ",\n"
              << "  \"T3_sctma_unit_rhos_0p5\": " << t3_unit_05 << ",\n"
              << "  \"T3_dirty_swave_2p0\": " << t3_swave_2 << ",\n"
              << "  \"T3_dirty_swave_gl_err\": " << std::abs(t3_swave_2 - sw_gl) << ",\n"
              << "  \"T4_bruggeman_p0p25\": " << t4_brugg_p025 << ",\n"
              << "  \"T4_li_lin_8K\": " << t4_li_lin << ",\n"
              << "  \"T4_li_par_8K\": " << t4_li_par << ",\n"
              << "  \"T5_gek_star\": " << gek_star << ",\n"
              << "  \"T5_Z_theory\": " << Z_theory << ",\n"
              << "  \"T5_Z_mc_200k\": " << Z_mc << "\n"
              << "}\n";
    return 0;
}
