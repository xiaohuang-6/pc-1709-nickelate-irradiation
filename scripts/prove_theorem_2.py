#!/usr/bin/env python3
"""Theorem 2: Conductance-factor cancellation in Theta_rho = rho_0 / (d rho/dT)
(improves relative to Delta rho_0, while raw dose remains tighter), censored Tobit
likelihood across S1-S6, LOOCV, and Finkel'stein 2D localization falsification."""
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
from scipy.special import digamma, ndtr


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


def finkelstein_tc_ratio(Rsq, gamma):
    """Exact Finkel'stein (1987, 1994) 2D diffusive fermionic localization formula.
    t = e^2 R_sq / (2 pi^2 hbar); gamma = ln(hbar / (k_B Tc0 tau_el)) > 0."""
    e = 1.602176634e-19
    hbar = 1.054571817e-34
    t = Rsq * e * e / (2.0 * math.pi * math.pi * hbar)
    if t <= 0.0:
        return 1.0
    a = 1.0 / gamma - t / 4.0
    b = math.sqrt(t / 2.0)
    if a - b <= 0.0:
        return 0.0
    val = math.exp(gamma) * ((a + b) / (a - b)) ** (-1.0 / math.sqrt(2.0 * t))
    return min(1.0, max(0.0, val))


def tobit_nll(x_obs, y_obs, x_cen, y_cen_hi, model_fn, sigma=0.08):
    """Gaussian censored negative log-likelihood: exact on y_obs, P(Y <= y_cen_hi) on censored points."""
    nll = 0.0
    for xi, yi in zip(x_obs, y_obs):
        r = (yi - model_fn(xi)) / sigma
        nll += 0.5 * r * r + math.log(sigma * math.sqrt(2.0 * math.pi))
    for xi, yhi in zip(x_cen, y_cen_hi):
        mu = model_fn(xi)
        p = max(1e-300, float(ndtr((yhi - mu) / sigma)))
        nll -= math.log(p)
    return nll


def fit_all_models(pts_obs, pts_cen, key, sigma=0.08):
    x_obs = np.array([p[key] for p in pts_obs], dtype=float)
    y_obs = np.array([p['Tc_ratio'] for p in pts_obs], dtype=float)
    x_cen = np.array([p[key] for p in pts_cen], dtype=float)
    y_cen = np.array([p['Tc_cen_ratio'] for p in pts_cen], dtype=float)
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    xmax = float(max(np.max(x_obs), np.max(x_cen) if len(x_cen) else 0.0))

    models = {
        'AG': lambda x, xc: ag_t(max(0.0, x) / xc),
        'Linear': lambda x, xc: max(0.0, 1.0 - x / xc),
        'Sqrt': lambda x, xc: math.sqrt(max(0.0, 1.0 - max(0.0, x) / xc)),
        'Hyperbolic_DirtyS_EK': lambda x, xc: 1.0 / (1.0 + max(0.0, x) / xc),
    }
    res = {}
    for mname, fn in models.items():
        # (a) Uncensored OLS fit (only interior points)
        opt_o = minimize_scalar(
            lambda xc: float(np.sum((y_obs - np.array([fn(xi, xc) for xi in x_obs])) ** 2)),
            bounds=(xmax * 0.2, xmax * 15.0),
            method='bounded',
        )
        xc_o = float(opt_o.x)
        sse_o = float(opt_o.fun)
        # (b) Censored Tobit MLE including Tc < 0.4 K endpoints
        opt_c = minimize_scalar(
            lambda xc: tobit_nll(x_obs, y_obs, x_cen, y_cen, lambda x: fn(x, xc), sigma=sigma),
            bounds=(xmax * 0.2, xmax * 15.0),
            method='bounded',
        )
        xc_c = float(opt_c.x)
        nll_c = float(opt_c.fun)
        cen_preds = [float(fn(xi, xc_o)) for xi in x_cen]
        cen_preds_mle = [float(fn(xi, xc_c)) for xi in x_cen]
        res[mname] = {
            'uncensored_xc': xc_o,
            'uncensored_RMSE': math.sqrt(sse_o / len(y_obs)),
            'uncensored_R2': 1.0 - sse_o / ss_tot,
            'uncensored_pred_at_censored': cen_preds,
            'tobit_xc': xc_c,
            'tobit_nll': nll_c,
            'tobit_AIC': 2.0 * 1 + 2.0 * nll_c,
            'tobit_pred_at_censored': cen_preds_mle,
        }
    return res


def main():
    # --- 1. SymPy invariance proof ---
    G, tau0, alpha_P, kB, T, hbar = sp.symbols('G tau0 alpha_P kB T hbar', positive=True)
    rho0 = 1 / (G * tau0)
    slope = alpha_P * kB / (G * hbar)
    Theta = sp.simplify(rho0 / slope)
    assert sp.diff(Theta, G) == 0, Theta
    assert sp.simplify(Theta - hbar / (alpha_P * kB * tau0)) == 0
    # Verify AG argument invariance:
    # alpha * Tc0 / (2*pi*Tc) = hbar / (4*pi*kB*Tc*tau0) = (alpha_P / (4*pi)) * (Theta / Tc)
    ag_arg_orig = hbar / (4 * sp.pi * kB * T * tau0)
    ag_arg_theta = (alpha_P / (4 * sp.pi)) * (Theta / T)
    assert sp.simplify(ag_arg_orig - ag_arg_theta) == 0

    # --- 2. Load exact vector-extracted Ranna S1-S6 dataset ---
    raw = json.load(open('data/ranna_2025_vectors.json'))
    rows = []
    pristine_rows = []
    for sname, sdata in raw['samples'].items():
        pts = sdata['points']
        p0 = pts[0]
        Tc0 = p0['Tc']
        r0 = p0['rho0']
        a0 = p0['slope_dRdT'] * 1e-4  # mOhm*cm/K
        th0 = r0 / a0
        pristine_rows.append({
            'sample': sname, 'Tc0': Tc0, 'rho0': r0, 'A0': a0,
            'Theta0': th0, 'dTc_w0': p0['delta_Tc_fwhm'], 'Rsq0_5nm': r0 * 2000.0,
        })
        for p in pts:
            a = p['slope_dRdT'] * 1e-4 if p['slope_dRdT'] is not None else None
            th = p['rho0'] / a if a is not None else None
            dth = (th - th0) if th is not None else None
            rows.append({
                'sample': sname,
                'dose': p['dose'],
                'Tc': p['Tc'],
                'Tc0': Tc0,
                'Tc_ratio': p['Tc'] / Tc0,
                'Tc_cen_ratio': (p['censored_Tc_upper'] / Tc0) if p['censored_Tc_upper'] is not None else None,
                'rho0': p['rho0'],
                'drho0': p['rho0'] - r0,
                'rho_ratio': p['rho0'] / r0,
                'A_mOhm_cm_K': a,
                'A_ratio': (a / a0) if a is not None else None,
                'Theta_K': th,
                'dTheta_K': dth,
                'Theta_ratio': (th / th0) if th is not None else None,
                'dTheta_over_Tc0': (dth / Tc0) if dth is not None else None,
                'drho0_over_A': ((p['rho0'] - r0) / a) if a is not None else None,
                'delta_Tc_fwhm': p['delta_Tc_fwhm'],
                'Rsq_5nm_Ohm': p['rho0'] * 2000.0,
                'censored': p['censored_Tc_upper'] is not None,
            })

    obs_all = [r for r in rows if r['dose'] > 0 and not r['censored'] and r['A_mOhm_cm_K'] is not None]
    cen_all = [r for r in rows if r['censored'] and r['A_mOhm_cm_K'] is not None]
    obs_noS4 = [r for r in obs_all if r['sample'] != 'S4']

    # --- 3. Scatter ratios across films ---
    drho_max_points = {r['sample']: r['drho0'] for r in rows if r['censored'] or (r['sample'] == 'S6' and r['dose'] == 5.0)}
    dth_max_points = {r['sample']: r['dTheta_K'] for r in rows if r['censored'] or (r['sample'] == 'S6' and r['dose'] == 5.0)}
    a_ratio_max = {s: max(r['A_ratio'] for r in rows if r['sample'] == s and r['A_ratio'] is not None) for s in raw['samples']}
    drho_scatter_S1_S2 = drho_max_points['S2'] / drho_max_points['S1']
    dth_ratio_S1_S2 = dth_max_points['S2'] / dth_max_points['S1']
    drho_scatter_S1_S6 = drho_max_points['S6'] / drho_max_points['S1']
    th_ratio_hi_dose = [
        max(r['Theta_ratio'] for r in rows if r['sample'] == s and r['Theta_ratio'] is not None)
        for s in raw['samples']
    ]

    # --- 4. Model fits (uncensored OLS + censored Tobit MLE) ---
    fits_all = {}
    for key in ['drho0', 'rho0', 'dTheta_K', 'dTheta_over_Tc0', 'drho0_over_A', 'dose']:
        fits_all[key] = fit_all_models(obs_all, cen_all, key, sigma=0.08)
    fits_noS4 = {}
    for key in ['drho0', 'dTheta_K', 'dTheta_over_Tc0', 'dose']:
        fits_noS4[key] = fit_all_models(obs_noS4, cen_all, key, sigma=0.08)

    # --- 5. Leave-one-sample-out CV for AG on drho0 vs dTheta_K vs dose ---
    loocv = {}
    for key in ['drho0', 'dTheta_K', 'dose']:
        sq_errs = []
        for hold in sorted(set(r['sample'] for r in obs_all)):
            tr = [r for r in obs_all if r['sample'] != hold]
            te = [r for r in obs_all if r['sample'] == hold]
            xmax = max(r[key] for r in tr)
            opt = minimize_scalar(
                lambda xc: sum((r['Tc_ratio'] - ag_t(max(0.0, r[key]) / xc)) ** 2 for r in tr),
                bounds=(xmax * 0.2, xmax * 10.0),
                method='bounded',
            )
            xc = float(opt.x)
            for r in te:
                sq_errs.append((r['Tc_ratio'] - ag_t(max(0.0, r[key]) / xc)) ** 2)
        loocv[key] = {'AG_RMSE': math.sqrt(sum(sq_errs) / len(sq_errs)), 'n_points': len(sq_errs)}

    # --- 6. Individual sample dTc/dDose and implied Planckian alpha_P ---
    per_sample = {}
    for sname, sdata in raw['samples'].items():
        pts = sdata['points']
        tc0 = pts[0]['Tc']
        r0 = pts[0]['rho0']
        a0 = pts[0]['slope_dRdT'] * 1e-4
        th0 = r0 / a0
        # linear slope Tc vs dose (using all points with Tc > 0.4, or include censored endpoint as 0.0 for slope comparison)
        ds = np.array([p['dose'] for p in pts])
        ts = np.array([p['Tc'] for p in pts])
        slope_all = float(np.polyfit(ds, ts, 1)[0])
        pts_pos = [p for p in pts if p['censored_Tc_upper'] is None]
        slope_pos = float(np.polyfit([p['dose'] for p in pts_pos], [p['Tc'] for p in pts_pos], 1)[0])
        # AG fit on dTheta_K for samples with >= 2 positive points having slope
        s_obs = [r for r in rows if r['sample'] == sname and r['dose'] > 0 and not r['censored'] and r['dTheta_K'] is not None]
        s_cen = [r for r in rows if r['sample'] == sname and r['censored'] and r['dTheta_K'] is not None]
        if s_obs:
            xmax = max([r['dTheta_K'] for r in s_obs] + [r['dTheta_K'] for r in s_cen])
            opt = minimize_scalar(
                lambda xc: tobit_nll(
                    [r['dTheta_K'] for r in s_obs], [r['Tc_ratio'] for r in s_obs],
                    [r['dTheta_K'] for r in s_cen], [r['Tc_cen_ratio'] for r in s_cen],
                    lambda x: ag_t(max(0.0, x) / xc), sigma=0.05,
                ),
                bounds=(max(10.0, xmax * 0.25), xmax * 5.0),
                method='bounded',
            )
            dth_c = float(opt.x)
            alpha_p = math.pi * math.exp(-0.5772156649015329) * tc0 / dth_c
        else:
            dth_c = None
            alpha_p = None
        per_sample[sname] = {
            'Tc0_K': tc0, 'rho0_pristine': r0, 'A0_mOhm_cm_K': a0, 'Theta0_K': th0,
            'dTc_dDose_all_K_per_Ccm2': slope_all,
            'dTc_dDose_uncensored_K_per_Ccm2': slope_pos,
            'max_A_ratio': a_ratio_max[sname],
            'AG_tobit_dTheta_c_K': dth_c,
            'implied_Planckian_alpha_P': alpha_p,
        }

    # --- 7. Pristine baseline correlations ---
    def pearson(xs, ys):
        return float(np.corrcoef(xs, ys)[0, 1])

    tc0s = [p['Tc0'] for p in pristine_rows]
    pristine_corr = {
        'rho0_vs_Tc0': pearson([p['rho0'] for p in pristine_rows], tc0s),
        'A0_vs_Tc0': pearson([p['A0'] for p in pristine_rows], tc0s),
        'Theta0_vs_Tc0': pearson([p['Theta0'] for p in pristine_rows], tc0s),
        'dTc_w0_vs_Tc0': pearson([p['dTc_w0'] for p in pristine_rows], tc0s),
        'n': len(pristine_rows),
    }

    # --- 8. Finkel'stein 2D localization test & R_sq contradiction ---
    c_light = 299792458.0
    h = 6.62607015e-34
    hbar_f = h / (2.0 * math.pi)
    eps0 = 8.8541878128e-12
    kB = 1.380649e-23
    wpl = 5500.0 * 100.0 * c_light * 2.0 * math.pi
    gamma_S1_0 = math.log(hbar_f * eps0 * wpl * wpl * 0.107461e-5 / (kB * 16.5029))
    gamma_S1_8 = math.log(hbar_f * eps0 * wpl * wpl * 0.195148e-5 / (kB * 16.5029))
    fink = {
        'R_Q_pair_Ohm': h / (4.0 * (1.602176634e-19) ** 2),
        'R_Q_single_Ohm': h / (1.602176634e-19) ** 2,
        'S1_8C_Rsq_5nm_Ohm': 0.195148 * 2000.0,
        'S6_pristine_Rsq_5nm_Ohm': 0.986787 * 2000.0,
        'S6_to_S1_8C_Rsq_ratio': 0.986787 / 0.195148,
        'gamma_S1_pristine_cervasio': gamma_S1_0,
        'gamma_S1_8C_cervasio': gamma_S1_8,
        'S1_8C_predicted_Tc_ratio_phys_gamma': finkelstein_tc_ratio(0.195148 * 2000.0, gamma_S1_8),
        'S1_8C_predicted_Tc_ratio_gamma5': finkelstein_tc_ratio(0.195148 * 2000.0, 5.0),
        'S6_pristine_predicted_Tc_ratio_gamma5': finkelstein_tc_ratio(0.986787 * 2000.0, 5.0),
    }

    # Verify key mathematical invariants (honest S4-inclusive, S4-excluded, and dose > dTheta > drho0 ranking!)
    alpha_vals = [v['implied_Planckian_alpha_P'] for v in per_sample.values() if v['implied_Planckian_alpha_P'] is not None]
    alpha_noS4 = [v['implied_Planckian_alpha_P'] for k, v in per_sample.items() if k != 'S4' and v['implied_Planckian_alpha_P'] is not None]
    assert fits_all['dTheta_K']['AG']['uncensored_R2'] > fits_all['drho0']['AG']['uncensored_R2'] + 0.8
    assert fits_all['dose']['AG']['uncensored_R2'] > fits_all['dTheta_K']['AG']['uncensored_R2'] + 0.25
    assert fits_all['dose']['AG']['tobit_nll'] < fits_all['dTheta_K']['AG']['tobit_nll'] - 20.0
    assert fits_all['dose']['AG']['tobit_nll'] < fits_all['dose']['Hyperbolic_DirtyS_EK']['tobit_nll'] - 15.0
    assert fits_noS4['dTheta_K']['AG']['tobit_nll'] < fits_noS4['dTheta_K']['Hyperbolic_DirtyS_EK']['tobit_nll'] - 5.0
    assert fits_all['dTheta_K']['Hyperbolic_DirtyS_EK']['tobit_nll'] < fits_all['dTheta_K']['AG']['tobit_nll']
    assert fink['S1_8C_predicted_Tc_ratio_phys_gamma'] > 0.95

    out = {
        'theorem': 'T2: Multiplicative conductance cancellation in Theta_rho = rho_0 / (d rho/dT) (improves over drho0; inferior to raw dose)',
        'sympy_invariance_verified': True,
        'scaling_variable_assessment': {
            'single_variable_collapse_across_films': False,
            'improvement_strictly_relative_to': 'drho0',
            'best_AG_variable': 'dose',
            'implied_alpha_P_min_all6': min(alpha_vals),
            'implied_alpha_P_max_all6': max(alpha_vals),
            'implied_alpha_P_ratio_max_over_min_all6': max(alpha_vals) / min(alpha_vals),
            'implied_alpha_P_ratio_max_over_min_excl_S4': max(alpha_noS4) / min(alpha_noS4),
        },
        'scatter_metrics': {
            'drho0_S2_over_S1_at_suppression': drho_scatter_S1_S2,
            'drho0_S6_over_S1': drho_scatter_S1_S6,
            'A_ratio_max_by_sample': a_ratio_max,
            'dTheta_S2_over_S1_at_suppression': dth_ratio_S1_S2,
            'dTheta_S1_8C_K': dth_max_points['S1'],
            'dTheta_S2_6p56C_K': dth_max_points['S2'],
            'dTheta_S6_5C_K': dth_max_points['S6'],
            'Theta_ratio_high_dose_min': min(th_ratio_hi_dose),
            'Theta_ratio_high_dose_max': max(th_ratio_hi_dose),
            'Theta_ratio_high_dose_all6': th_ratio_hi_dose,
        },
        'fits_all_6_samples': fits_all,
        'fits_excl_S4_sensitivity': fits_noS4,
        'loocv_AG': loocv,
        'per_sample': per_sample,
        'pristine_correlations': pristine_corr,
        'finkelstein_2d_test': fink,
        'all_rows': rows,
    }
    os.makedirs('data', exist_ok=True)
    with open('data/results_t2.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(
        f"T2 OK: AG R2 drho0={fits_all['drho0']['AG']['uncensored_R2']:.4f} -> "
        f"dTheta={fits_all['dTheta_K']['AG']['uncensored_R2']:.4f} | "
        f"Tobit NLL AG={fits_all['dTheta_K']['AG']['tobit_nll']:.2f} vs "
        f"HYP={fits_all['dTheta_K']['Hyperbolic_DirtyS_EK']['tobit_nll']:.2f} | "
        f"Fink S1_8C={fink['S1_8C_predicted_Tc_ratio_phys_gamma']:.4f}"
    )


if __name__ == '__main__':
    main()
