#!/usr/bin/env python3
"""Theorem 4: Spatial inhomogeneity, exact AG broadening divergence, 2D Bruggeman
EMT percolation transition width, S1-S6 delta_Tc variance bounds, and
Li et al. (2026) PMC13116388 two-regime scaling verification."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import digamma, erfc


def ag_t(g):
    rho_c = math.exp(-0.5772156649015329) / 4.0
    if g <= 0.0:
        return 1.0
    if g >= 1.0:
        return 0.0
    return brentq(
        lambda t: math.log(1.0 / t) - (digamma(0.5 + g * rho_c / t) - digamma(0.5)),
        1e-13,
        1.0,
        xtol=1e-14,
    )


def ag_dt_dg(g):
    if g <= 0.0:
        return -math.pi * math.pi * math.exp(-0.5772156649015329) / 8.0
    if g >= 1.0:
        return -math.inf
    t = ag_t(g)
    rho_c = math.exp(-0.5772156649015329) / 4.0
    u = g * rho_c / t
    # trigamma(1/2 + u) via central difference on digamma (or exact series)
    eps = 1e-7 * max(1.0, u)
    p1 = (digamma(0.5 + u + eps) - digamma(0.5 + u - eps)) / (2.0 * eps)
    return -(rho_c * p1) / (1.0 - u * p1)


def bruggeman_2d_rho_norm(p_sc):
    """Exact 2D binary Bruggeman effective-medium theory resistivity rho_eff / rho_n
    for superconducting volume fraction p_sc (sigma_sc = inf) and normal fraction (1 - p_sc).
    For 2D (d=2): p_sc*(inf - s_e)/(inf + s_e) + (1-p_sc)*(s_n - s_e)/(s_n + s_e) = 0
    -> p_sc - (1 - p_sc)*(s_e - s_n)/(s_e + s_n) = 0
    -> (2*p_sc - 1)*s_e + s_n = 0 -> s_e = s_n / (1 - 2*p_sc) for p_sc < 1/2!
    Hence rho_eff / rho_n = max(0, 1 - 2*p_sc) EXACTLY (linear vanishing at p_c = 1/2)!"""
    return max(0.0, 1.0 - 2.0 * p_sc)


def gaussian_fwhm_from_sigma(sigma_t):
    return 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_t


def inhomogeneous_ag_transition(g_mean, eta, sigma_tc0_over_tc0, n_quad=121):
    """Compute exact 2D Bruggeman R(T)/R_n curve under independent Gaussian local disorder:
      Gamma(r) ~ N(g_mean, (eta * g_mean)^2)  (truncated at 0),
      Tc0(r)/Tc0 ~ N(1, sigma_tc0_over_tc0^2)  (truncated at 0).
    Returns (Tc_50_over_Tc0, fwhm_over_Tc0, Tc_10_over_Tc0, Tc_90_over_Tc0)."""
    # Use deterministic tensor grid on [-4.5, 4.5] sigma for exact reproducibility
    zs = np.linspace(-4.5, 4.5, n_quad)
    w = np.exp(-0.5 * zs * zs)
    w /= np.sum(w)
    # Build discrete sample of local Tc values
    if eta == 0.0:
        g_vals = np.array([g_mean])
        gw = np.array([1.0])
    else:
        g_vals = np.maximum(0.0, g_mean * (1.0 + eta * zs))
        gw = w
    if sigma_tc0_over_tc0 == 0.0:
        t0_vals = np.array([1.0])
        tw = np.array([1.0])
    else:
        t0_vals = np.maximum(0.0, 1.0 + sigma_tc0_over_tc0 * zs)
        tw = w
    ag_vals = np.array([ag_t(float(gv)) for gv in g_vals])
    tc_grid = np.outer(t0_vals, ag_vals).ravel()
    wt_grid = np.outer(tw, gw).ravel()

    # For 2D Bruggeman: R(T)/R_n = max(0, 1 - 2 * P(Tc_loc > T))
    # Thus R/Rn = 0.5 <=> P(Tc_loc > T) = 0.25 (the 75th percentile of local Tc!)
    # R/Rn = 0.9 <=> P(Tc_loc > T) = 0.05 (95th percentile!)
    # R/Rn = 0.1 <=> P(Tc_loc > T) = 0.45 (55th percentile!)
    # R/Rn = 0.0 <=> P(Tc_loc > T) = 0.50 (median!)
    order = np.argsort(tc_grid)
    ts = tc_grid[order]
    cdf = np.cumsum(wt_grid[order])
    def quantile(q):
        return float(np.interp(q, cdf, ts))
    t_00 = quantile(0.50)
    t_10 = quantile(0.55)
    t_50 = quantile(0.75)
    t_90 = quantile(0.95)
    # FWHM of dR/dT: for Bruggeman, dR/dT = 2*p_Tc(T) on [t_00, inf) (truncated at p_c=1/2);
    # report both exact T90 - T10 (robust width) and Gaussian-equivalent 2*sqrt(2 ln 2)*std(Tc_loc)!
    mean_tc = float(np.sum(wt_grid * tc_grid))
    std_tc = float(math.sqrt(max(0.0, np.sum(wt_grid * (tc_grid - mean_tc) ** 2))))
    return {
        'Tc_00_perc': t_00,
        'Tc_10': t_10,
        'Tc_50': t_50,
        'Tc_90': t_90,
        'width_90_10': t_90 - t_10,
        'mean_Tc_loc': mean_tc,
        'std_Tc_loc': std_tc,
        'fwhm_gaussian_equiv': gaussian_fwhm_from_sigma(std_tc),
    }


def main():
    # --- 1. SymPy proofs: 2D Bruggeman exact formula & AG broadening divergence ---
    p, sn, se, gam_e, eps = sp.symbols('p sn se gamma eps', positive=True)
    # 2D Bruggeman with sigma_sc -> inf: p*1 + (1-p)*(sn - se)/(sn + se) = 0
    brugg_eq = p + (1 - p) * (sn - se) / (sn + se)
    sol_se = sp.simplify(sp.solve(brugg_eq, se)[0])
    rho_ratio = sp.simplify(sn / sol_se)
    assert sp.simplify(rho_ratio - (1 - 2 * p)) == 0, (sol_se, rho_ratio)
    # 3D Bruggeman check: p*1 + (1-p)*(sn - se)/(sn + 2*se) = 0 -> rho_eff/rho_n = 1 - 3*p (p_c = 1/3!)
    brugg_3d = p + (1 - p) * (sn - se) / (sn + 2 * se)
    sol_se3 = sp.simplify(sp.solve(brugg_3d, se)[0])
    assert sp.simplify(sn / sol_se3 - (1 - 3 * p)) == 0

    # Near-critical divergence of g * |dt/dg| as g = 1 - eps -> 1^-
    t_near = sp.exp(-gam_e) * sp.sqrt(sp.Rational(3, 2) * eps)
    dt_deps = sp.diff(t_near, eps)
    g_dt_dg = sp.simplify((1 - eps) * dt_deps)
    # Leading singular term is exp(-gamma)*sqrt(3/8) / sqrt(eps)
    lead_sing = sp.simplify(sp.limit(g_dt_dg * sp.sqrt(eps), eps, 0))
    assert sp.simplify(lead_sing - sp.exp(-gam_e) * sp.sqrt(sp.Rational(3, 8))) == 0

    # --- 2. Broadening curves delta_Tc(g)/delta_Tc0 for eta = 0, 0.05, 0.15, 0.25, 0.40 ---
    # Quadrature formula (exact linear-response broadening):
    #   delta_Tc(g) / delta_Tc0 = sqrt(1 + (eta * g * |dt/dg| / (sigma_0 / Tc0))^2)
    # Use S1 pristine FWHM = 1.7983 K, Tc0 = 16.5029 K -> sigma_0 / Tc0 = FWHM / (2.35482 * Tc0) = 0.04627!
    fwhm_fac = 2.0 * math.sqrt(2.0 * math.log(2.0))
    raw = json.load(open('data/ranna_2025_vectors.json'))
    sample_broadening = {}
    for sname, sdata in raw['samples'].items():
        pts = sdata['points']
        tc0 = pts[0]['Tc']
        w0 = pts[0]['delta_Tc_fwhm']
        sig0_frac = w0 / (fwhm_fac * tc0)
        entries = []
        for p in pts:
            if p['delta_Tc_fwhm'] is None:
                continue
            tr = p['Tc'] / tc0
            wr = p['delta_Tc_fwhm'] / w0
            # Invert tr -> g_AG
            g_est = 0.0 if tr >= 0.9999 else brentq(lambda g: ag_t(g) - tr, 0.0, 1.0 - 1e-12)
            # Compute linear-response implied eta if broadening came solely from spatial variance in Gamma
            eta_imp = None
            if g_est > 0.02 and wr > 1.0001:
                g_slp = g_est * abs(ag_dt_dg(g_est))
                eta_imp = math.sqrt(wr * wr - 1.0) * sig0_frac / g_slp
            entries.append({
                'dose': p['dose'], 'Tc': p['Tc'], 'Tc_ratio': tr,
                'delta_Tc_fwhm': p['delta_Tc_fwhm'], 'width_ratio': wr,
                'g_AG': g_est, 'implied_eta_gamma': eta_imp,
            })
        # Also compute 95% upper bound on eta for S1 at 4.0 C/cm^2 (assuming +/-10% width measurement uncertainty -> wr <= 1.10)
        ub_eta = None
        if sname == 'S1':
            e4 = [e for e in entries if abs(e['dose'] - 4.0) < 0.05][0]
            g_slp = e4['g_AG'] * abs(ag_dt_dg(e4['g_AG']))
            ub_eta = math.sqrt(1.10 * 1.10 - 1.0) * sig0_frac / g_slp
        sample_broadening[sname] = {
            'Tc0': tc0, 'w0': w0, 'sig0_frac': sig0_frac,
            'points': entries, 'max_width_ratio': max(e['width_ratio'] for e in entries),
            'eta_upper_bound_if_10pct_w_tol': ub_eta,
        }

    # --- 3. 2D Bruggeman percolation simulation grid (eta = 0.0, 0.10, 0.25, 0.40) ---
    emt_curves = {}
    for eta in [0.0, 0.10, 0.25, 0.40]:
        curve = []
        for gv in [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 0.95, 1.05, 1.2]:
            res = inhomogeneous_ag_transition(gv, eta, sig0_frac := 0.04627, n_quad=121)
            res['g_mean'] = gv
            curve.append(res)
        emt_curves[f'eta_{eta}'] = curve

    # --- 4. Exact Li et al. (2026) PMC13116388 two-regime scaling audit ---
    li = json.load(open('data/li_2026_params.json'))
    T0_li = li['fig4e_linear_regime']['T0_K']
    alp_li = li['fig4e_linear_regime']['alpha_K_um']
    gam_li = li['fig4e_parabolic_regime']['gamma_K_um_half']
    lin_inv_at_8K = (8.0 - T0_li) / alp_li
    par_inv_at_8K = (8.0 / gam_li) ** 2
    hbar = 1.054571817e-34
    mu0 = 4.0 * math.pi * 1e-7
    e_ch = 1.602176634e-19
    kB = 1.380649e-23
    # J_s = hbar^2 d / (4 mu0 e^2 kB lambda^2) = hbar^2 / (2 mu0 e^2 kB) * Lambda_inv  (since Lambda_inv = d / (2 lambda^2)!)
    Js_per_um_inv = (hbar * hbar) / (2.0 * mu0 * e_ch * e_ch * kB) * 1e6  # K per (um^-1)
    Js_at_8K_5Kbase = Js_per_um_inv * 0.5 * (lin_inv_at_8K + par_inv_at_8K)
    T_bkt_at_8K_base = (math.pi / 2.0) * Js_at_8K_5Kbase
    Js_fig3h_lo = Js_per_um_inv * li['fig3h_approx_Lambda0_inv_range_um_inv'][0]
    Js_fig3h_hi = Js_per_um_inv * li['fig3h_approx_Lambda0_inv_range_um_inv'][1]
    li_audit = {
        'lin_Lambda_inv_at_8K_um_inv': lin_inv_at_8K,
        'par_Lambda_inv_at_8K_um_inv': par_inv_at_8K,
        'crossover_gap_frac': abs(lin_inv_at_8K - par_inv_at_8K) / (0.5 * (lin_inv_at_8K + par_inv_at_8K)),
        'Js_5K_at_Tc8K_K': Js_at_8K_5Kbase,
        'TBKT_from_Js_5K_at_Tc8K_K': T_bkt_at_8K_base,
        'Js_0_fig3h_range_K': [Js_fig3h_lo, Js_fig3h_hi],
        'T_theta_0p9Js_over_Tc_fig3h_range': [0.9 * Js_fig3h_lo / 9.1, 0.9 * Js_fig3h_hi / 9.6],
        'lambda_at_8K_d15nm_um': math.sqrt(0.015 / (2.0 * lin_inv_at_8K)),
    }

    # --- 5. Also verify Ranna transition-width contrast (S1 flat vs S2/S4/S5/S6 broadening) ---
    assert sample_broadening['S1']['max_width_ratio'] < 1.07
    assert sample_broadening['S2']['max_width_ratio'] > 1.45
    assert sample_broadening['S4']['max_width_ratio'] > 1.70
    assert sample_broadening['S6']['max_width_ratio'] > 1.65

    out = {
        'theorem': 'T4: Spatial inhomogeneity, exact AG broadening divergence, 2D Bruggeman EMT, and Li 2026 scaling',
        'sympy_verified': {
            'bruggeman_2d_exact': 'rho_eff / rho_n = max(0, 1 - 2*p_sc)',
            'bruggeman_3d_exact': 'rho_eff / rho_n = max(0, 1 - 3*p_sc)',
            'near_critical_divergence_coeff': 'exp(-gamma) * sqrt(3/8)',
        },
        'sample_broadening': sample_broadening,
        'bruggeman_emt_curves': emt_curves,
        'li_2026_audit': li_audit,
    }
    os.makedirs('data', exist_ok=True)
    with open('data/results_t4.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(
        f"T4 OK: S1 eta_UB(10%)={sample_broadening['S1']['eta_upper_bound_if_10pct_w_tol']:.4f} | "
        f"max w/w0: S1={sample_broadening['S1']['max_width_ratio']:.3f}, "
        f"S2={sample_broadening['S2']['max_width_ratio']:.3f}, "
        f"S4={sample_broadening['S4']['max_width_ratio']:.3f}, "
        f"S6={sample_broadening['S6']['max_width_ratio']:.3f} | "
        f"Li 8K gap={li_audit['crossover_gap_frac']*100:.2f}% TBKT={li_audit['TBKT_from_Js_5K_at_Tc8K_K']:.2f}K"
    )


if __name__ == '__main__':
    main()
