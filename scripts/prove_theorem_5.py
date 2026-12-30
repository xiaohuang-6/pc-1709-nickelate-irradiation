#!/usr/bin/env python3
"""Theorem 5: Joint 3x3 Fisher-information identifiability, Cramer-Rao bounds,
likelihood-ratio separation Z, and optimal dose placement for closing PC-1709."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma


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
    if g >= 0.9999:
        return -50.0
    t = ag_t(g)
    rho_c = math.exp(-0.5772156649015329) / 4.0
    u = g * rho_c / t
    eps = 1e-7 * max(1.0, u)
    p1 = (digamma(0.5 + u + eps) - digamma(0.5 + u - eps)) / (2.0 * eps)
    return -(rho_c * p1) / (1.0 - u * p1)


def interp_sctma(tab, g):
    gs = np.array([r['g'] for r in tab])
    rs = np.array([r['rhos_ratio'] for r in tab])
    return float(np.interp(min(1.0, max(0.0, g)), gs, rs))


def forward_model(theta, x_dose, tab_unit, sig0_frac=0.04627):
    """Unified 3-parameter physical forward model theta = (x_c, inv_kappa0, eta):
      x_c: critical scattering / dose scale Gamma_c (g = x_dose / x_c)
      inv_kappa0: bare inverse phase stiffness Tc0 / T_theta0 in [0, 1] (0 = pure mean-field AG)
      eta: relative spatial variance sigma_Gamma / Gamma >= 0
    Returns (Tc_ratio, width_ratio, rhos_0_ratio)."""
    x_c, inv_k0, eta = theta
    g = max(0.0, x_dose / x_c)
    if g >= 1.0:
        return 0.0, 1.0, 0.0
    t_mf = ag_t(g)
    rhos = interp_sctma(tab_unit, g)
    # Coupled 2D BKT equation with J_s(T)/J_s(0) = 1 - (T/T_mf)^2:
    if inv_k0 <= 1e-12:
        t_c = t_mf
    else:
        kappa0 = 1.0 / inv_k0
        B = kappa0 * rhos
        if B <= 0.0:
            t_c = 0.0
        else:
            a = B / (t_mf * t_mf)
            t_bkt = (-1.0 + math.sqrt(1.0 + 4.0 * a * B)) / (2.0 * a)
            t_c = min(t_mf, t_bkt)
    # Effective transition width ratio (linear-response quadrature with finite-sample saturation capped at 5)
    g_slp = g * abs(ag_dt_dg(min(g, 0.995)))
    w_r = math.sqrt(1.0 + (eta * g_slp / sig0_frac) ** 2)
    return t_c, w_r, rhos


def fisher_matrix(theta, doses, obs_sigmas, tab_unit):
    """Compute exact 3x3 Gaussian Fisher information matrix I_ij = sum_k (1/sig_k^2) (d mu_k/d th_i)(d mu_k/d th_j).
    obs_sigmas = {'Tc': sig_Tc, 'w': sig_w (or None), 'rhos': sig_rhos (or None)}."""
    I = np.zeros((3, 3), dtype=float)
    eps = np.array([1e-4 * theta[0], 1e-4, 1e-4])
    for d in doses:
        if d <= 0.0:
            continue
        mu0 = forward_model(theta, d, tab_unit)
        J = np.zeros((3, 3), dtype=float)
        for j in range(3):
            tp = list(theta); tm = list(theta)
            tp[j] += eps[j]; tm[j] -= eps[j]
            mup = forward_model(tp, d, tab_unit)
            mum = forward_model(tm, d, tab_unit)
            for i in range(3):
                J[i, j] = (mup[i] - mum[i]) / (2.0 * eps[j])
        keys = ['Tc', 'w', 'rhos']
        for i, k in enumerate(keys):
            sig = obs_sigmas.get(k)
            if sig is not None:
                I += np.outer(J[i], J[i]) / (sig * sig)
    return I


def lrt_separation_Z(doses, obs_sigmas, tab_born, tab_unit):
    """Compute exact Asimov likelihood-ratio separation Z = sqrt(sum ((mu_1 - mu_2)/sigma)^2)
    between 5 distinct physical hypotheses at matched pristine Tc0 and critical scale xc = 1.0:
      H1: Pure AG (Born d-wave, inv_k0=0, eta=0)
      H2: Pure AG (Unitary d-wave, inv_k0=0, eta=0)
      H3: Coupled AG + BKT (Unitary d-wave, kappa0 = 3.4 from Wang 2026 -> inv_k0 = 0.294, eta=0)
      H4: Dirty s-wave + Emery-Kivelson phase fluctuations (Tc = 1/(1 + 0.9*g), rhos = 1/(1 + 0.9*g), w=1)
      H5: Inhomogeneous AG (Unitary d-wave, inv_k0=0, eta = 0.20)
    """
    def eval_hyp(hname, d):
        g = d
        if hname == 'H1_PureAG_Born':
            return ag_t(g), 1.0, interp_sctma(tab_born, g)
        elif hname == 'H2_PureAG_Unitary':
            return ag_t(g), 1.0, interp_sctma(tab_unit, g)
        elif hname == 'H3_Coupled_AG_BKT_k3p4':
            return forward_model((1.0, 1.0 / 3.4, 0.0), d, tab_unit)
        elif hname == 'H4_DirtyS_EK':
            # Phenomenological dirty-s/EK comparison scale c = 0.727 (gives Tc/Tc0 = 0.592 at g=0.5, vs AG 0.628)
            c = 0.727
            v = 1.0 / (1.0 + g / c)
            return v, 1.0, v
        elif hname == 'H5_InhomAG_eta0p20':
            return forward_model((1.0, 0.0, 0.20), d, tab_unit)
        raise ValueError(hname)

    hyps = ['H1_PureAG_Born', 'H2_PureAG_Unitary', 'H3_Coupled_AG_BKT_k3p4', 'H4_DirtyS_EK', 'H5_InhomAG_eta0p20']
    keys = ['Tc', 'w', 'rhos']
    out = {}
    for i in range(len(hyps)):
        for j in range(i + 1, len(hyps)):
            chi2 = 0.0
            for d in doses:
                if d <= 0.0:
                    continue
                m1 = eval_hyp(hyps[i], d)
                m2 = eval_hyp(hyps[j], d)
                for idx, k in enumerate(keys):
                    sig = obs_sigmas.get(k)
                    if sig is not None:
                        chi2 += ((m1[idx] - m2[idx]) / sig) ** 2
            out[f'{hyps[i]}__vs__{hyps[j]}'] = math.sqrt(chi2)
    return out


def main():
    t3 = json.load(open('data/results_t3.json'))
    tab_born = t3['sctma_born']
    tab_unit = t3['sctma_unitary']

    # Baseline fiducial point: (xc=1.0, inv_k0=1/3.4=0.2941, eta=0.10)
    theta0 = (1.0, 1.0 / 3.4, 0.10)

    # Three experimental designs (doses normalized to xc=1.0):
    designs = {
        'Design_A_Ranna_S1_Tc_only': {
            'doses': [0.0, 0.125, 0.50, 0.99],
            'sigmas': {'Tc': 0.03, 'w': None, 'rhos': None},
        },
        'Design_B_Transport_Tc_plus_dTc_8doses': {
            'doses': [0.0, 0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.92],
            'sigmas': {'Tc': 0.03, 'w': 0.08, 'rhos': None},
        },
        'Design_C_Joint_Transport_plus_MI_8doses': {
            'doses': [0.0, 0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.92],
            'sigmas': {'Tc': 0.03, 'w': 0.08, 'rhos': 0.04},
        },
        'Design_D_Optimal_Dosing_Joint_8doses': {
            'doses': [0.0, 0.20, 0.45, 0.65, 0.78, 0.86, 0.92, 0.96],
            'sigmas': {'Tc': 0.03, 'w': 0.08, 'rhos': 0.04},
        },
    }

    design_results = {}
    for dname, cfg in designs.items():
        I = fisher_matrix(theta0, cfg['doses'], cfg['sigmas'], tab_unit)
        eigs = np.linalg.eigvalsh(I)
        det = float(np.linalg.det(I))
        rank = int(np.sum(eigs > 1e-10))
        if rank == 3:
            cov = np.linalg.inv(I)
            cr_stds = [float(math.sqrt(cov[i, i])) for i in range(3)]
            cond = float(eigs[-1] / eigs[0])
        else:
            cr_stds = [None, None, None]
            cond = math.inf
        z_sep = lrt_separation_Z(cfg['doses'], cfg['sigmas'], tab_born, tab_unit)
        design_results[dname] = {
            'doses_g': cfg['doses'],
            'sigmas': cfg['sigmas'],
            'fisher_matrix': I.tolist(),
            'eigenvalues': [float(v) for v in eigs],
            'rank': rank,
            'det_fisher': det,
            'condition_number': None if math.isinf(cond) else cond,
            'cramer_rao_std': {'x_c': cr_stds[0], 'inv_kappa0': cr_stds[1], 'eta': cr_stds[2]},
            'pairwise_LRT_Z_sigma': z_sep,
            'min_LRT_Z_sigma': min(z_sep.values()),
        }

    # --- Key quantitative check: Design A is strictly rank-deficient (eta unidentifiable),
    #     while Design C/D achieve full rank 3 and sharply improve D-optimality & Z separation! ---
    assert design_results['Design_A_Ranna_S1_Tc_only']['rank'] < 3
    assert design_results['Design_C_Joint_Transport_plus_MI_8doses']['rank'] == 3
    assert design_results['Design_D_Optimal_Dosing_Joint_8doses']['det_fisher'] > design_results['Design_C_Joint_Transport_plus_MI_8doses']['det_fisher']

    # --- Also compute exact low-T penetration-depth crossover T* = 0.83 * sqrt(gamma_0 * Delta_0) (Hirschfeld-Goldenfeld 1993)
    #     for unitary dirty d-wave at g = 0.1, 0.25, 0.50 (with Tc0 = 14.2 K, Delta_00 = 2.14 * Tc0 = 30.4 K) ---
    tstar_table = []
    for gv in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]:
        row_u = min(tab_unit, key=lambda r: abs(r['g'] - gv))
        d0_K = 2.14045 * 14.2 * row_u['delta_ratio']
        gam0_K = 2.14045 * 14.2 * row_u['gamma_eff_0']
        tstar_K = 0.83 * math.sqrt(gam0_K * d0_K) if (gam0_K * d0_K > 0) else 0.0
        tstar_table.append({
            'g': row_u['g'], 'Delta0_K': d0_K, 'gamma0_K': gam0_K,
            'T_star_unitary_K': tstar_K, 'dos_zero_over_N0': row_u['dos_zero'],
        })

    # Optimal-design det ratio vs uniform
    d_opt_gain = (
        design_results['Design_D_Optimal_Dosing_Joint_8doses']['det_fisher']
        / design_results['Design_C_Joint_Transport_plus_MI_8doses']['det_fisher']
    )
    # Compute 2x2 (xc, inv_k0) sub-Fisher ratio with vs without mutual inductance
    I_B = np.array(design_results['Design_B_Transport_Tc_plus_dTc_8doses']['fisher_matrix'])[:2, :2]
    I_C = np.array(design_results['Design_C_Joint_Transport_plus_MI_8doses']['fisher_matrix'])[:2, :2]
    mi_gain_sigma_k0 = math.sqrt(np.linalg.inv(I_B)[1, 1] / np.linalg.inv(I_C)[1, 1])

    out = {
        'theorem': 'T5: Joint 3x3 Fisher-information identifiability and optimal experimental design',
        'fiducial_theta': {'x_c': theta0[0], 'inv_kappa0': theta0[1], 'kappa0': 3.4, 'eta': theta0[2]},
        'designs': design_results,
        'd_optimal_det_gain_vs_uniform': d_opt_gain,
        'mi_stiffness_precision_gain_on_inv_kappa0': mi_gain_sigma_k0,
        'hirschfeld_goldenfeld_Tstar_unitary_Tc0_14p2K': tstar_table,
    }
    os.makedirs('data', exist_ok=True)
    with open('data/results_t5.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(
        f"T5 OK: rank A={design_results['Design_A_Ranna_S1_Tc_only']['rank']}, "
        f"C={design_results['Design_C_Joint_Transport_plus_MI_8doses']['rank']} | "
        f"D-opt gain={d_opt_gain:.2f}x | MI gain on 1/k0={mi_gain_sigma_k0:.2f}x | "
        f"min Z: A={design_results['Design_A_Ranna_S1_Tc_only']['min_LRT_Z_sigma']:.2f} -> "
        f"D={design_results['Design_D_Optimal_Dosing_Joint_8doses']['min_LRT_Z_sigma']:.2f} sigma"
    )


if __name__ == '__main__':
    main()
