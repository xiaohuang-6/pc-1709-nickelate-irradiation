#!/usr/bin/env python3
"""Theorem 5: Joint 3x3 Fisher-information identifiability, true D-optimal dose
optimization (coordinate-exchange + continuous refinement + Kiefer-Wolfowitz
approximate-design equivalence certificate) with sensitivity to g_max and the
near-critical width law, physics-derived dirty-s + Emery-Kivelson model from
Theorem 3, and profiled Asimov likelihood-ratio separations Z_prof."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import digamma

EULER_GAMMA = 0.5772156649015329
RHO_C = math.exp(-EULER_GAMMA) / 4.0
SIG0_S1 = 0.046274757571637244
PI_HALF = 0.5 * math.pi


def ag_t(g):
    if g <= 0.0:
        return 1.0
    if g >= 1.0:
        return 0.0
    return brentq(
        lambda t: math.log(1.0 / t) - (digamma(0.5 + g * RHO_C / t) - digamma(0.5)),
        1e-13,
        1.0,
        xtol=1e-14,
    )


def ag_dt_dg(g):
    if g <= 0.0:
        return -math.pi * math.pi * math.exp(-EULER_GAMMA) / 8.0
    if g >= 0.9999:
        return -50.0
    t = ag_t(g)
    u = g * RHO_C / t
    eps = 1e-7 * max(1.0, u)
    p1 = (digamma(0.5 + u + eps) - digamma(0.5 + u - eps)) / (2.0 * eps)
    return -(RHO_C * p1) / (1.0 - u * p1)


def dirty_swave_rhos(gtilde):
    """Exact zero-T dirty isotropic s-wave superfluid density from Theorem 3:
    r_s(gtilde) = int_0^inf du / [cosh(u) * (cosh(u) + gtilde)], gtilde = Gamma_tot / Delta_0.
    For gtilde >> 1, r_s(gtilde) = (pi/2)/gtilde - ln(2*gtilde)/gtilde^2 + O(gtilde^-3),
    so r_s(gtilde_0 + s*g)/r_s(gtilde_0) -> 1 / (1 + g / g_EK) with g_EK = gtilde_0 / s."""
    if gtilde <= 0.0:
        return 1.0
    if abs(gtilde - 1.0) < 1e-9:
        return PI_HALF - 1.0
    if gtilde < 1.0:
        return (PI_HALF - (2.0 / math.sqrt(1.0 - gtilde * gtilde)) * math.atan(math.sqrt((1.0 - gtilde) / (1.0 + gtilde)))) / gtilde
    return (PI_HALF - (2.0 / math.sqrt(gtilde * gtilde - 1.0)) * math.atanh(math.sqrt((gtilde - 1.0) / (gtilde + 1.0)))) / gtilde


def dirty_s_ek_ratio(g, g_ek, gtilde0=2.0):
    """Physics-derived dirty-s + Emery-Kivelson (kappa_s = 1 phase-stiffness-limited) ratio:
    rho_s(0; g) / rho_s(0; 0) = T_c(g) / T_c0 = r_s(gtilde_0 * (1 + g / g_ek)) / r_s(gtilde_0),
    where g_ek = Gamma_0 / Gamma_scale is the dose at which added scattering equals pristine Gamma_0.
    As gtilde_0 -> inf, this reduces identically to 1 / (1 + g / g_ek)."""
    if g <= 0.0:
        return 1.0
    if math.isinf(gtilde0):
        return 1.0 / (1.0 + g / g_ek)
    return dirty_swave_rhos(gtilde0 * (1.0 + g / g_ek)) / dirty_swave_rhos(gtilde0)


def make_sctma_interp(gs_tab, rs_tab):
    """C^1-smooth monotone cubic Hermite (PCHIP) interpolant through SCTMA knots,
    avoiding piecewise-linear derivative kinks during D-optimal dose optimization."""
    return PchipInterpolator(gs_tab, rs_tab, extrapolate=False)


def interp_sctma(fn_tab, g):
    if g <= 0.0:
        return 1.0
    if g >= 1.0:
        return 0.0
    return float(fn_tab(g))


def width_ratio(g, eta, sig0_frac=SIG0_S1, width_law='unbounded'):
    """Width ratio delta_Tc(g) / delta_Tc(0) under three explicit near-critical laws:
      - 'unbounded': linear-response quadrature sqrt(1 + (eta * g |dt/dg| / sig0)^2), g capped at 0.995
      - 'saturated_2x': smooth saturation 1 + tanh(w_lin - 1) capping w/w0 -> 2.0 (matching Ranna S1-S6 range)
      - 'rel_noise': same w_lin curve, paired with sigma_w(g) = 0.08 * w_lin(g) in Fisher matrix."""
    if g <= 0.0 or eta <= 0.0:
        return 1.0
    g_slp = g * abs(ag_dt_dg(min(g, 0.995)))
    w_lin = math.sqrt(1.0 + (eta * g_slp / sig0_frac) ** 2)
    if width_law == 'saturated_2x':
        return 1.0 + math.tanh(w_lin - 1.0)
    return w_lin


def forward_model(theta, x_dose, fn_u, width_law='unbounded', sig0_frac=SIG0_S1):
    """3-parameter forward model theta = (x_c, inv_kappa0, eta) -> (Tc/Tc0, w/w0, rhos/rhos0)."""
    x_c, inv_k0, eta = theta
    g = max(0.0, x_dose / x_c)
    if g >= 1.0:
        return 0.0, 1.0, 0.0
    t_mf = ag_t(g)
    rhos = interp_sctma(fn_u, g)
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
    w_r = width_ratio(g, eta, sig0_frac=sig0_frac, width_law=width_law)
    return t_c, w_r, rhos


def single_point_info(theta, d, obs_sigmas, fn_u, width_law='unbounded'):
    """3x3 Gaussian Fisher information contribution I_1(d) from a single irradiated dose d."""
    if d <= 0.0:
        return np.zeros((3, 3), dtype=float)
    eps = np.array([1e-4 * theta[0], 1e-4, 1e-4])
    mu0 = forward_model(theta, d, fn_u, width_law=width_law)
    J = np.zeros((3, 3), dtype=float)
    for j in range(3):
        tp = list(theta)
        tm = list(theta)
        tp[j] += eps[j]
        tm[j] -= eps[j]
        if tm[1] < 0.0:
            tm[1] = 0.0
            mup = forward_model(tp, d, fn_u, width_law=width_law)
            for i in range(3):
                J[i, j] = (mup[i] - mu0[i]) / eps[j]
        else:
            mup = forward_model(tp, d, fn_u, width_law=width_law)
            mum = forward_model(tm, d, fn_u, width_law=width_law)
            for i in range(3):
                J[i, j] = (mup[i] - mum[i]) / (2.0 * eps[j])
    I1 = np.zeros((3, 3), dtype=float)
    keys = ['Tc', 'w', 'rhos']
    for i, k in enumerate(keys):
        sig = obs_sigmas.get(k)
        if sig is not None:
            sig_eff = sig * mu0[1] if (k == 'w' and width_law == 'rel_noise') else sig
            I1 += np.outer(J[i], J[i]) / (sig_eff * sig_eff)
    return I1


def fisher_matrix(theta, doses, obs_sigmas, fn_u, width_law='unbounded'):
    I = np.zeros((3, 3), dtype=float)
    for d in doses:
        I += single_point_info(theta, d, obs_sigmas, fn_u, width_law=width_law)
    return I


def det_summary(I):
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
    return eigs, det, rank, cr_stds, cond


def optimize_exact_d_optimal(theta, obs_sigmas, fn_u, g_max, n_irr=7, width_law='unbounded', n_grid=241, n_starts=24):
    """Exact discrete D-optimal design (g_0 = 0 anchored, n_irr doses in (0, g_max])
    via multi-start Fedorov coordinate-exchange on a fine grid followed by continuous
    1D Brent coordinate refinement, plus Kiefer-Wolfowitz approximate-design bound."""
    grid = np.linspace(0.0, g_max, n_grid)[1:]  # exclude pristine 0.0 (zero info)
    I_grid = np.array([single_point_info(theta, float(g), obs_sigmas, fn_u, width_law=width_law) for g in grid])

    # 1. Kiefer-Wolfowitz relaxed (approximate) optimal design on grid via vertex-direction Frank-Wolfe
    m = len(grid)
    w = np.full(m, 1.0 / m)
    for it in range(1500):
        I_w = np.tensordot(w, I_grid, axes=(0, 0))
        I_inv = np.linalg.inv(I_w)
        # directional derivative d(log det I)/d(delta_g) = tr(I^-1 I_1(g)) - p
        sens = np.einsum('ij,kji->k', I_inv, I_grid)
        k_best = int(np.argmax(sens))
        max_sens = float(sens[k_best])
        if max_sens - 3.0 < 1e-6:
            break
        # Exact optimal step size for adding mass at rank-1..3 update (damped line search)
        alpha = 2.0 / (it + 4.0)
        best_a = alpha
        best_ld = float(np.linalg.slogdet(I_w)[1])
        for a in (alpha, 0.5 * alpha, 0.25 * alpha, 0.05, 0.01, 0.002):
            if a <= 0.0 or a >= 1.0:
                continue
            I_try = (1.0 - a) * I_w + a * I_grid[k_best]
            ld = float(np.linalg.slogdet(I_try)[1])
            if ld > best_ld:
                best_ld = ld
                best_a = a
        w *= (1.0 - best_a)
        w[k_best] += best_a
    I_w = np.tensordot(w, I_grid, axes=(0, 0))
    I_inv = np.linalg.inv(I_w)
    kw_max_sens = float(np.max(np.einsum('ij,kji->k', I_inv, I_grid)))
    kw_det_scaled = float(np.linalg.det(n_irr * I_w))
    kw_support = [
        {'g': float(grid[k]), 'weight': float(w[k])}
        for k in range(m)
        if w[k] > 1e-3
    ]

    # 2. Multi-start coordinate-exchange for exact n_irr-point design
    rng = np.random.default_rng(17092026)
    starts = [
        np.linspace(0, m - 1, n_irr, dtype=int),
        np.clip(np.round(np.array([0.2, 0.45, 0.65, 0.78, 0.86, 0.92, 0.96]) / 0.96 * (m - 1)).astype(int), 0, m - 1),
    ]
    # Also seed from rounded KW support weights
    if kw_support:
        kw_idx = []
        for s in kw_support:
            idx_g = int(np.argmin(np.abs(grid - s['g'])))
            kw_idx.extend([idx_g] * max(1, int(round(s['weight'] * n_irr))))
        while len(kw_idx) < n_irr:
            kw_idx.append(int(np.argmin(np.abs(grid - kw_support[0]['g']))))
        starts.append(np.array(kw_idx[:n_irr], dtype=int))
    for _ in range(n_starts - len(starts)):
        starts.append(rng.integers(0, m, size=n_irr))

    best_det = -1.0
    best_idx = None
    for st in starts:
        idx = np.array(st, dtype=int).copy()
        cur_I = np.sum(I_grid[idx], axis=0)
        cur_det = float(np.linalg.det(cur_I))
        for _pass in range(25):
            improved = False
            for pos in range(n_irr):
                I_minus = cur_I - I_grid[idx[pos]]
                # Fast vectorized determinant over all grid candidates
                cand = I_minus[None, :, :] + I_grid
                dets = np.linalg.det(cand)
                k_new = int(np.argmax(dets))
                if dets[k_new] > cur_det * (1.0 + 1e-12):
                    idx[pos] = k_new
                    cur_I = I_minus + I_grid[k_new]
                    cur_det = float(dets[k_new])
                    improved = True
            if not improved:
                break
        if cur_det > best_det:
            best_det = cur_det
            best_idx = idx.copy()

    # 3. Continuous 1D coordinate refinement on (0, g_max]
    doses_irr = sorted([float(grid[k]) for k in best_idx])
    I_cur = sum(single_point_info(theta, d, obs_sigmas, fn_u, width_law=width_law) for d in doses_irr)
    det_cur = float(np.linalg.det(I_cur))
    half_step = g_max / (n_grid - 1)
    for _pass in range(6):
        improved = False
        for pos in range(n_irr):
            d_old = doses_irr[pos]
            I_minus = I_cur - single_point_info(theta, d_old, obs_sigmas, fn_u, width_law=width_law)
            lo = max(1e-4, d_old - 2.0 * half_step)
            hi = min(g_max, d_old + 2.0 * half_step)
            res = minimize_scalar(
                lambda x: -float(np.linalg.det(I_minus + single_point_info(theta, float(x), obs_sigmas, fn_u, width_law=width_law))),
                bounds=(lo, hi),
                method='bounded',
                options={'xatol': 1e-5},
            )
            d_cand = float(res.x)
            det_cand = -float(res.fun)
            # Also check exact upper boundary g_max
            I_hi = I_minus + single_point_info(theta, g_max, obs_sigmas, fn_u, width_law=width_law)
            det_hi = float(np.linalg.det(I_hi))
            if det_hi > det_cand:
                d_cand, det_cand = g_max, det_hi
            if det_cand > det_cur * (1.0 + 1e-10):
                doses_irr[pos] = d_cand
                I_cur = I_minus + single_point_info(theta, d_cand, obs_sigmas, fn_u, width_law=width_law)
                det_cur = det_cand
                improved = True
        if not improved:
            break

    doses_full = [0.0] + sorted(doses_irr)
    kw_eff = (det_cur / kw_det_scaled) ** (1.0 / 3.0) if kw_det_scaled > 0 else 0.0
    return {
        'doses_g': doses_full,
        'det_fisher': det_cur,
        'kw_relaxed_det_scaled': kw_det_scaled,
        'kw_max_sensitivity': kw_max_sens,
        'kw_d_efficiency': float(kw_eff),
        'kw_support': kw_support,
        'fisher_matrix': I_cur,
    }


def make_hypothesis_eval(fn_b, fn_u, gtilde0_ek=2.0):
    """Evaluate exact observables (Tc/Tc0, w/w0, rhos/rhos0) for hypothesis h with parameters params."""
    def eval_h(hname, d, params):
        if hname == 'H1_PureAG_Born':
            xc = params[0]
            g = max(0.0, d / xc)
            return (ag_t(g), 1.0, interp_sctma(fn_b, g)) if g < 1.0 else (0.0, 1.0, 0.0)
        if hname == 'H2_PureAG_Unitary':
            xc = params[0]
            g = max(0.0, d / xc)
            return (ag_t(g), 1.0, interp_sctma(fn_u, g)) if g < 1.0 else (0.0, 1.0, 0.0)
        if hname == 'H3_Coupled_AG_BKT_k3p4':
            xc, inv_k0 = params
            return forward_model((xc, inv_k0, 0.0), d, fn_u)
        if hname == 'H4_DirtyS_EK':
            g_ek = params[0]
            v = dirty_s_ek_ratio(d, g_ek, gtilde0=gtilde0_ek)
            return (v, 1.0, v)
        if hname == 'H5_InhomAG_eta0p20':
            xc, eta = params
            return forward_model((xc, 0.0, eta), d, fn_u)
        raise ValueError(hname)

    truth_params = {
        'H1_PureAG_Born': (1.0,),
        'H2_PureAG_Unitary': (1.0,),
        'H3_Coupled_AG_BKT_k3p4': (1.0, 1.0 / 3.4),
        'H4_DirtyS_EK': (0.727,),
        'H5_InhomAG_eta0p20': (1.0, 0.20),
    }
    return eval_h, truth_params


def lrt_separations(doses, obs_sigmas, fn_b, fn_u, gtilde0_ek=2.0):
    """Compute BOTH:
      1. fixed_Z: matched-parameter Asimov LRT Z (historical upper bound with xc=1.0 fixed)
      2. profiled_Z: directed Asimov LRT Z_prof(H_true -> H_alt) minimizing chi2 over ALL
         unknown nuisance parameters of H_alt (x_c, inv_k0, g_ek, eta).
    """
    eval_h, truth_params = make_hypothesis_eval(fn_b, fn_u, gtilde0_ek=gtilde0_ek)
    hyps = list(truth_params.keys())
    keys = ['Tc', 'w', 'rhos']
    d_pos = [d for d in doses if d > 0.0]

    def chi2_of(h_alt, p_alt, mu_true_list):
        c2 = 0.0
        for d, mt in zip(d_pos, mu_true_list):
            ma = eval_h(h_alt, d, p_alt)
            for idx, k in enumerate(keys):
                sig = obs_sigmas.get(k)
                if sig is not None:
                    diff = (mt[idx] - ma[idx]) / sig
                    c2 += diff * diff
        return c2

    def min_chi2_profile(h_alt, mu_true_list):
        if h_alt in ('H1_PureAG_Born', 'H2_PureAG_Unitary', 'H4_DirtyS_EK'):
            # Wide coarse log-grid + local Brent over single positive scale parameter (no 0.25 clip!)
            grid = np.geomspace(0.05, 10.0, 90)
            vals = [chi2_of(h_alt, (float(x),), mu_true_list) for x in grid]
            best_i = int(np.argmin(vals))
            lo = float(grid[max(0, best_i - 2)])
            hi = float(grid[min(len(grid) - 1, best_i + 2)])
            if best_i == 0:
                lo = 0.01
            res = minimize_scalar(
                lambda x: chi2_of(h_alt, (float(x),), mu_true_list),
                bounds=(lo, hi),
                method='bounded',
                options={'xatol': 1e-8},
            )
            return float(res.fun), [float(res.x)]
        if h_alt == 'H3_Coupled_AG_BKT_k3p4':
            # 2D profile over (x_c in [0.4, 6.0], inv_k0 in [0.0, 1.0])
            best_c2 = math.inf
            best_p = [1.0, 0.0]
            for xc in (0.7, 0.9, 1.0, 1.15, 1.4, 2.0):
                for ik in (0.0, 0.15, 0.3, 0.5, 0.8):
                    v = chi2_of(h_alt, (xc, ik), mu_true_list)
                    if v < best_c2:
                        best_c2, best_p = v, [xc, ik]
            res = minimize(
                lambda p: chi2_of(h_alt, (float(p[0]), float(p[1])), mu_true_list),
                best_p,
                method='L-BFGS-B',
                bounds=[(0.35, 8.0), (0.0, 1.0)],
            )
            if res.fun < best_c2:
                best_c2 = float(res.fun)
                best_p = [float(res.x[0]), float(res.x[1])]
            # Also explicitly check boundary inv_k0 = 0 (exact nesting check!)
            res0 = minimize_scalar(
                lambda x: chi2_of(h_alt, (float(x), 0.0), mu_true_list),
                bounds=(0.4, 6.0),
                method='bounded',
                options={'xatol': 1e-8},
            )
            if res0.fun < best_c2:
                best_c2 = float(res0.fun)
                best_p = [float(res0.x), 0.0]
            return best_c2, best_p
        if h_alt == 'H5_InhomAG_eta0p20':
            # 2D profile over (x_c in [0.4, 4.0], eta in [0.0, 0.6])
            best_c2 = math.inf
            best_p = [1.0, 0.0]
            for xc in (0.85, 0.95, 1.0, 1.08, 1.2):
                for et in (0.0, 0.05, 0.15, 0.25):
                    v = chi2_of(h_alt, (xc, et), mu_true_list)
                    if v < best_c2:
                        best_c2, best_p = v, [xc, et]
            res = minimize(
                lambda p: chi2_of(h_alt, (float(p[0]), float(p[1])), mu_true_list),
                best_p,
                method='L-BFGS-B',
                bounds=[(0.4, 4.0), (0.0, 0.6)],
            )
            if res.fun < best_c2:
                best_c2 = float(res.fun)
                best_p = [float(res.x[0]), float(res.x[1])]
            res0 = minimize_scalar(
                lambda x: chi2_of(h_alt, (float(x), 0.0), mu_true_list),
                bounds=(0.4, 4.0),
                method='bounded',
                options={'xatol': 1e-8},
            )
            if res0.fun < best_c2:
                best_c2 = float(res0.fun)
                best_p = [float(res0.x), 0.0]
            return best_c2, best_p
        raise ValueError(h_alt)

    fixed_out = {}
    prof_out = {}
    prof_fits = {}
    for i in range(len(hyps)):
        hi = hyps[i]
        mu_i = [eval_h(hi, d, truth_params[hi]) for d in d_pos]
        for j in range(len(hyps)):
            if i == j:
                continue
            hj = hyps[j]
            c2_prof, p_best = min_chi2_profile(hj, mu_i)
            prof_out[f'{hi}__to__{hj}'] = math.sqrt(max(0.0, c2_prof))
            prof_fits[f'{hi}__to__{hj}'] = [round(v, 6) for v in p_best]
            if i < j:
                c2_fix = chi2_of(hj, truth_params[hj], mu_i)
                fixed_out[f'{hi}__vs__{hj}'] = math.sqrt(max(0.0, c2_fix))
    return fixed_out, prof_out, prof_fits


def main():
    t3 = json.load(open('data/results_t3.json'))
    tab_born = t3['sctma_born']
    tab_unit = t3['sctma_unitary']
    gs_b = np.array([r['g'] for r in tab_born])
    rs_b = np.array([r['rhos_ratio'] for r in tab_born])
    gs_u = np.array([r['g'] for r in tab_unit])
    rs_u = np.array([r['rhos_ratio'] for r in tab_unit])
    fn_b = make_sctma_interp(gs_b, rs_b)
    fn_u = make_sctma_interp(gs_u, rs_u)

    theta0 = (1.0, 1.0 / 3.4, 0.10)
    sig_joint = {'Tc': 0.03, 'w': 0.08, 'rhos': 0.04}

    # --- 1. True D-optimal optimization at g_max = 0.96 (unbounded width law) ---
    dopt_96 = optimize_exact_d_optimal(theta0, sig_joint, fn_u, g_max=0.96, n_irr=7, width_law='unbounded')

    # --- 2. Baseline designs + true D-optimal Design D_opt ---
    designs = {
        'Design_A_Ranna_S1_Tc_only': {
            'doses': [0.0, 0.125, 0.50, 0.99],
            'sigmas': {'Tc': 0.03, 'w': None, 'rhos': None},
        },
        'Design_B_Transport_Tc_plus_dTc_8doses': {
            'doses': [0.0, 0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.92],
            'sigmas': {'Tc': 0.03, 'w': 0.08, 'rhos': None},
        },
        'Design_C_Uniform_Joint_gmax0p92': {
            'doses': [0.0, 0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.92],
            'sigmas': sig_joint,
        },
        'Design_C_LastPt0p96_Check': {
            'doses': [0.0, 0.125, 0.25, 0.40, 0.55, 0.70, 0.82, 0.96],
            'sigmas': sig_joint,
        },
        'Design_D_HandPicked_Legacy_gmax0p96': {
            'doses': [0.0, 0.20, 0.45, 0.65, 0.78, 0.86, 0.92, 0.96],
            'sigmas': sig_joint,
        },
        'Design_D_Opt_Exact_gmax0p96': {
            'doses': dopt_96['doses_g'],
            'sigmas': sig_joint,
        },
    }

    design_results = {}
    for dname, cfg in designs.items():
        I = fisher_matrix(theta0, cfg['doses'], cfg['sigmas'], fn_u, width_law='unbounded')
        eigs, det, rank, cr_stds, cond = det_summary(I)
        z_fix, z_prof, p_fits = lrt_separations(cfg['doses'], cfg['sigmas'], fn_b, fn_u, gtilde0_ek=2.0)
        # Non-nested / genuine detection pairs (excluding exact nested H2->H3 and H2->H5 where alt contains true)
        non_nested_keys = [
            k for k in z_prof
            if k not in ('H2_PureAG_Unitary__to__H3_Coupled_AG_BKT_k3p4', 'H2_PureAG_Unitary__to__H5_InhomAG_eta0p20')
        ]
        design_results[dname] = {
            'doses_g': [round(float(x), 6) for x in cfg['doses']],
            'sigmas': cfg['sigmas'],
            'fisher_matrix': I.tolist(),
            'eigenvalues': [float(v) for v in eigs],
            'rank': rank,
            'det_fisher': det,
            'condition_number': None if math.isinf(cond) else cond,
            'cramer_rao_std': {'x_c': cr_stds[0], 'inv_kappa0': cr_stds[1], 'eta': cr_stds[2]},
            'pairwise_LRT_Z_fixed_legacy': z_fix,
            'directed_LRT_Z_profiled': z_prof,
            'profiled_nuisance_params': p_fits,
            'min_LRT_Z_fixed': min(z_fix.values()),
            'min_LRT_Z_profiled_non_nested': min(z_prof[k] for k in non_nested_keys),
        }

    # --- 3. Sensitivity to upper dose limit g_max ---
    det_C92 = design_results['Design_C_Uniform_Joint_gmax0p92']['det_fisher']
    det_Dhand = design_results['Design_D_HandPicked_Legacy_gmax0p96']['det_fisher']
    gmax_sens = {}
    for gm in (0.85, 0.90, 0.92, 0.96, 0.98):
        unif_d = list(np.linspace(0.0, gm, 8))
        I_u = fisher_matrix(theta0, unif_d, sig_joint, fn_u, width_law='unbounded')
        det_u = float(np.linalg.det(I_u))
        opt = optimize_exact_d_optimal(theta0, sig_joint, fn_u, g_max=gm, n_irr=7, width_law='unbounded')
        gmax_sens[f'gmax_{gm:.2f}'] = {
            'g_max': gm,
            'uniform_doses_g': [round(float(x), 5) for x in unif_d],
            'uniform_det': det_u,
            'opt_doses_g': [round(float(x), 5) for x in opt['doses_g']],
            'opt_det': opt['det_fisher'],
            'gain_opt_vs_C0p92': opt['det_fisher'] / det_C92,
            'gain_opt_vs_uniform_same_gmax': opt['det_fisher'] / det_u,
            'kw_max_sensitivity': opt['kw_max_sensitivity'],
            'kw_d_efficiency': opt['kw_d_efficiency'],
            'kw_support': opt['kw_support'],
        }

    # --- 4. Sensitivity to near-critical width law at g_max = 0.96 ---
    width_sens = {}
    for wl in ('unbounded', 'saturated_2x', 'rel_noise'):
        unif_96 = list(np.linspace(0.0, 0.96, 8))
        I_u = fisher_matrix(theta0, unif_96, sig_joint, fn_u, width_law=wl)
        det_u = float(np.linalg.det(I_u))
        opt = optimize_exact_d_optimal(theta0, sig_joint, fn_u, g_max=0.96, n_irr=7, width_law=wl)
        width_sens[wl] = {
            'uniform_96_det': det_u,
            'opt_doses_g': [round(float(x), 5) for x in opt['doses_g']],
            'opt_det': opt['det_fisher'],
            'gain_opt_vs_uniform_96': opt['det_fisher'] / det_u,
            'kw_d_efficiency': opt['kw_d_efficiency'],
            'kw_support': opt['kw_support'],
        }

    # --- 5. Dirty-s + EK derived model sensitivity over pristine dirtiness gtilde0 & kappa_s plateau check ---
    ek_sens = {}
    doses_opt = design_results['Design_D_Opt_Exact_gmax0p96']['doses_g']
    for gt0_label, gt0_val in (('gt0_1.0', 1.0), ('gt0_2.0', 2.0), ('gt0_5.0', 5.0), ('gt0_inf_hyperbolic', math.inf)):
        _, zp, _ = lrt_separations(doses_opt, sig_joint, fn_b, fn_u, gtilde0_ek=gt0_val)
        ek_sens[gt0_label] = {
            'H1_Born_to_H4_DirtyS_EK_Z_prof': zp['H1_PureAG_Born__to__H4_DirtyS_EK'],
            'H2_Unit_to_H4_DirtyS_EK_Z_prof': zp['H2_PureAG_Unitary__to__H4_DirtyS_EK'],
            'H4_DirtyS_EK_to_H2_Unit_Z_prof': zp['H4_DirtyS_EK__to__H2_PureAG_Unitary'],
            't_at_g0p5_for_gek0p727': dirty_s_ek_ratio(0.5, 0.727, gtilde0=gt0_val),
        }
    # Check Wang x=0.175 plateau if kappa_s = T_theta(0)/Tc0 = 3.009 (Tc = min(T_MF, kappa_s * Tc0 * r_s/r_s0))
    wang_plateau_g_onset = brentq(lambda g: 3.009 * dirty_s_ek_ratio(g, 0.727, gtilde0=2.0) - 1.0, 0.0, 5.0)

    # --- 6. Hirschfeld-Goldenfeld crossover T* ---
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

    # --- 7. Verify key invariants ---
    assert design_results['Design_A_Ranna_S1_Tc_only']['rank'] < 3
    assert design_results['Design_C_Uniform_Joint_gmax0p92']['rank'] == 3
    assert design_results['Design_D_Opt_Exact_gmax0p96']['det_fisher'] > det_Dhand
    assert design_results['Design_D_Opt_Exact_gmax0p96']['det_fisher'] > design_results['Design_C_LastPt0p96_Check']['det_fisher']
    assert dopt_96['kw_max_sensitivity'] <= 3.01, dopt_96['kw_max_sensitivity']
    # Nesting sanity checks: H2 is nested inside H3 (inv_k0=0) and H5 (eta=0)
    assert design_results['Design_D_Opt_Exact_gmax0p96']['directed_LRT_Z_profiled']['H2_PureAG_Unitary__to__H3_Coupled_AG_BKT_k3p4'] < 1e-6
    assert design_results['Design_D_Opt_Exact_gmax0p96']['directed_LRT_Z_profiled']['H2_PureAG_Unitary__to__H5_InhomAG_eta0p20'] < 1e-6
    # Dirty-s asymptotic identity check: gt0 -> inf matches 1/(1 + g/g_ek)
    assert abs(dirty_s_ek_ratio(0.5, 0.727, gtilde0=1e5) - 1.0 / (1.0 + 0.5 / 0.727)) < 1e-4

    gain_lastpt = design_results['Design_C_LastPt0p96_Check']['det_fisher'] / det_C92
    gain_dhand = det_Dhand / det_C92
    gain_dopt = design_results['Design_D_Opt_Exact_gmax0p96']['det_fisher'] / det_C92
    gain_dopt_vs_dhand = design_results['Design_D_Opt_Exact_gmax0p96']['det_fisher'] / det_Dhand
    I_B = np.array(design_results['Design_B_Transport_Tc_plus_dTc_8doses']['fisher_matrix'])[:2, :2]
    I_C = np.array(design_results['Design_C_Uniform_Joint_gmax0p92']['fisher_matrix'])[:2, :2]
    mi_gain_sigma_k0 = math.sqrt(np.linalg.inv(I_B)[1, 1] / np.linalg.inv(I_C)[1, 1])

    out = {
        'theorem': 'T5: Joint 3x3 Fisher-information identifiability, exact D-optimal optimization, derived dirty-s/EK model, and profiled LRT',
        'fiducial_theta': {'x_c': theta0[0], 'inv_kappa0': theta0[1], 'kappa0': 3.4, 'eta': theta0[2]},
        'dirty_s_ek_model': {
            'formula': 'r_s(gtilde_0 * (1 + g / g_ek)) / r_s(gtilde_0)',
            'asymptotic_gtilde0_inf': '1 / (1 + g / g_ek)',
            'default_gtilde0': 2.0,
            'default_g_ek': 0.727,
            'wang_kappa_s_3p009_plateau_onset_g': wang_plateau_g_onset,
            'sensitivity': ek_sens,
        },
        'designs': design_results,
        'd_opt_summary_gmax0p96': {
            'gain_lastpt_0p92_to_0p96_vs_C0p92': gain_lastpt,
            'gain_hand_legacy_vs_C0p92': gain_dhand,
            'gain_exact_opt_vs_C0p92': gain_dopt,
            'gain_exact_opt_vs_hand_legacy': gain_dopt_vs_dhand,
            'kw_relaxed_det_scaled': dopt_96['kw_relaxed_det_scaled'],
            'kw_max_sensitivity': dopt_96['kw_max_sensitivity'],
            'kw_d_efficiency': dopt_96['kw_d_efficiency'],
            'kw_support': dopt_96['kw_support'],
        },
        'gmax_sensitivity': gmax_sens,
        'width_law_sensitivity_gmax0p96': width_sens,
        'mi_stiffness_precision_gain_on_inv_kappa0': mi_gain_sigma_k0,
        'hirschfeld_goldenfeld_Tstar_unitary_Tc0_14p2K': tstar_table,
    }
    os.makedirs('data', exist_ok=True)
    with open('data/results_t5.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')

    zd = design_results['Design_D_Opt_Exact_gmax0p96']['directed_LRT_Z_profiled']
    print(
        f"T5 OK: rank A={design_results['Design_A_Ranna_S1_Tc_only']['rank']}, "
        f"C={design_results['Design_C_Uniform_Joint_gmax0p92']['rank']} | "
        f"det gain vs C92: lastPt={gain_lastpt:.2f}x hand={gain_dhand:.2f}x exactOpt={gain_dopt:.2f}x "
        f"(opt/hand={gain_dopt_vs_dhand:.2f}x, KW_eff={dopt_96['kw_d_efficiency']:.4f}, max_sens={dopt_96['kw_max_sensitivity']:.4f}) | "
        f"Z_prof(Dopt): B->U={zd['H1_PureAG_Born__to__H2_PureAG_Unitary']:.2f}, "
        f"BKT->U={zd['H3_Coupled_AG_BKT_k3p4__to__H2_PureAG_Unitary']:.2f}, "
        f"U->DS={zd['H2_PureAG_Unitary__to__H4_DirtyS_EK']:.2f}, "
        f"Inh->U={zd['H5_InhomAG_eta0p20__to__H2_PureAG_Unitary']:.2f}"
    )


if __name__ == '__main__':
    main()
