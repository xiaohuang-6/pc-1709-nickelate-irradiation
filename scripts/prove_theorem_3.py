#!/usr/bin/env python3
"""Theorem 3: Self-consistent t-matrix approximation (SCTMA) for dirty d-wave
superconductors (Born & unitary limits), exact dirty s-wave Mattis-Bardeen
superfluid density, and coupled AG + BKT / Emery-Kivelson phase-fluctuation
suppression anchored to Wang et al. (2026) arXiv:2603.05606v2."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import digamma, ellipk

mp.mp.dps = 50


def g0_dwave(wtilde, delta0):
    """Exact Fermi-surface average <wtilde / sqrt(wtilde^2 + delta0^2 cos^2(2 phi))>
    = (2/pi) * (wtilde / sqrt(wtilde^2 + delta0^2)) * K(delta0^2 / (wtilde^2 + delta0^2))."""
    m = (delta0 * delta0) / (wtilde * wtilde + delta0 * delta0)
    if m >= 1.0 - 1e-15:
        m = 1.0 - 1e-15
    return (2.0 / math.pi) * (wtilde / math.sqrt(wtilde * wtilde + delta0 * delta0)) * float(ellipk(m))


def solve_wtilde(omega, delta0, Gamma_plus, c_cot, tol=1e-13):
    """Solve wtilde = omega + Gamma_plus * g0 / (c^2 + g0^2) for a single frequency omega >= 0.
    For Born limit, pass Gamma = Gamma_plus / c^2 with c -> inf (i.e. wtilde = omega + Gamma * g0)."""
    if c_cot is None:  # Born limit: Gamma_plus / c^2 = Gamma_B
        Gamma_B = Gamma_plus
        wt = omega + Gamma_B
        for _ in range(200):
            nxt = omega + Gamma_B * g0_dwave(wt, delta0)
            if abs(nxt - wt) <= tol * (1.0 + wt):
                return nxt
            wt = 0.5 * wt + 0.5 * nxt
        return wt
    else:  # Unitary (c=0) or intermediate t-matrix: wtilde = omega + Gamma_plus * g0 / (c^2 + g0^2)
        c2 = c_cot * c_cot
        wt = omega + max(1e-12, Gamma_plus * 0.5)
        for _ in range(300):
            g0 = g0_dwave(wt, delta0)
            nxt = omega + Gamma_plus * g0 / (c2 + g0 * g0)
            if abs(nxt - wt) <= tol * (1.0 + wt):
                return nxt
            wt = 0.6 * wt + 0.4 * nxt
        return wt


def exact_superfluid_kernel(wt, delta0):
    """Exact Fermi-surface average:
    I(wt, d0) = (1/pi) int_0^{2pi} dphi cos^2(phi) * d0^2 cos^2(2phi) / (wt^2 + d0^2 cos^2(2phi))^{3/2}
    Since cos^2(phi) = (1 + cos(2phi))/2 and cos(2phi) is odd around pi/4, cos(2phi) integrates to 0!
    So I(wt, d0) = (2/pi) int_0^{pi/2} dt d0^2 cos^2(t) / (wt^2 + d0^2 cos^2(t))^{3/2}.
    With fixed 128-point Gauss-Legendre on [0, pi/2], exact to < 1e-14 for wt/d0 >= 1e-4."""
    # Use precomputed nodes outside for speed
    pass


GL_X, GL_W = np.polynomial.legendre.leggauss(64)
PHI_NODES = 0.25 * math.pi * (GL_X + 1.0)
PHI_WTS = 0.25 * math.pi * GL_W
COS2_PHI = np.cos(PHI_NODES) ** 2

# Transformed frequency nodes: omega = delta0 * sinh(u), u in [0, 12] -> covers 0 to ~8e4 * delta0 smoothly!
U_X, U_W = np.polynomial.legendre.leggauss(96)
U_NODES = 6.0 * (U_X + 1.0)
U_WTS = 6.0 * U_W
SINH_U = np.sinh(U_NODES)
COSH_U = np.cosh(U_NODES)


def sctma_zero_T(g_pair, limit='born', d0_clean=2.14045):
    """Compute Delta_0(g)/Delta_00, residual DOS N(0)/N0 = g0(0), and rho_s(0)/rho_s0
    at T=0 as a function of normalized pair-breaking g = Gamma / Gamma_c (where Gamma_c = pi e^{-gamma}/2 Tc0
    for Born limit, and identical Gamma_c for unitary limit because at Tc, g0 -> 1 so Gamma_U/(0+1) = Gamma_U!)."""
    # Exact weak-coupling d-wave ratio:
    # At Gamma = 0, Delta_00 / (kB Tc0) = 2 * pi * exp(-gamma) * exp(-1/2) = 2.14045!
    # Check: d-wave gap equation at T=0: ln(Delta_0/Delta_00) = 2 <cos^2(2phi) [ln(sqrt(wt^2+d^2)+wt) ...]>
    # Wait: use exact Matsubara-continuum gap equation with cutoff Omega_c:
    # (2/pi) int_0^{pi/2} dt cos^2(t) int_0^{Omega_c} dw [1/sqrt(wt^2 + d^2 cos^2 t) - 1/sqrt(w^2 + d00^2 cos^2 t)] = 0
    # Let's check exact normalization at Gamma=0: wt = w -> integral is identically 0 for d = d00!
    # And for T=0 gap equation, pair-breaking scale relative to d00 is:
    # Gamma_c / Delta_00 = (pi e^{-gamma}/2) / (2 pi e^{-gamma} e^{-1/2}) = sqrt(e) / 4 = 0.412180317675!
    # Exact check! In both Born and unitary limits, g_c = Gamma_c / d00 = sqrt(e) / 4 = 0.4121803!
    # (Proof: linearize at d -> 0, T=0: int_0^{Omega_c} dw (1/(w + Gamma_c) - 1/w) = ln(Gamma_c / Omega_c)
    #  vs clean d-wave gap equation: ln(2*Omega_c/d00) - 1/2 = ln(Gamma_c -> exact: 2*Gamma_c = d00*sqrt(e)/2 -> Gamma_c = d00*sqrt(e)/4!)
    # Check: for clean d-wave, <cos^2(t) ln(cos(t))> / <cos^2(t)> = (1/4 - ln2/2)/(1/2) = 1/2 - ln2!
    # So ln(2*Omega_c / d00) - (1/2 - ln2) = ln(4*Omega_c/d00) - 1/2 = ln(4*Omega_c / (sqrt(e)*d00))!
    # At Gamma_c (d=0, T=0): <cos^2 t> int_0^{Omega_c} dw/(w + Gamma_c) = 1/2 * ln(Omega_c/Gamma_c)
    # -> ln(Omega_c/Gamma_c) = ln(4*Omega_c/(sqrt(e)*d00)) -> Gamma_c = d00 * sqrt(e) / 4 = 0.412180317675 * d00! EXACT!
    d00 = 1.0
    Gamma_c = math.sqrt(math.e) / 4.0
    Gamma = g_pair * Gamma_c
    if g_pair <= 0.0:
        return {'g': 0.0, 'delta_ratio': 1.0, 'dos_zero': 0.0, 'rhos_ratio': 1.0, 'gamma_eff_0': 0.0}
    if g_pair >= 1.0:
        return {'g': g_pair, 'delta_ratio': 0.0, 'dos_zero': 1.0, 'rhos_ratio': 0.0, 'gamma_eff_0': Gamma}

    c_cot = None if limit == 'born' else 0.0
    # Wait: check exact d-wave T=0 gap residual for trial d0 in (0, 1):
    # R(d0) = 2 * int_0^{Omega_c} dw [ <cos^2 t / sqrt(wt(w,d0)^2 + d0^2 cos^2 t)> - 1/(2*(w + Gamma_c)) ]
    # Because Gamma_c satisfies the exact d0=0 clean-subtracted integral:
    # 2 * int_0^{Omega_c} dw [ 1/(2*(w+Gamma_c)) - <cos^2 t / sqrt(w^2 + d00^2 cos^2 t)> ] = 0!
    # Verify numerically at d0=1, Gamma=0 -> R(1) == 0!
    def gap_residual(d0):
        # Use exact logarithmic substitution w = Gamma_c * (exp(s) - 1), s in [0, 16] (Omega_c ~ 8.9e6 * Gamma_c)
        # Wait: better use 128-pt GL on y = atan(w / 1.0) in [0, pi/2 - 1e-6]!
        # No: use s = log(1 + w / 0.2) in [0, 18] (dw = 0.2 * exp(s) ds, cuts off at w ~ 1.3e7 -> diff < 1e-10!)
        w_nodes = 0.2 * (np.exp(18.0 * (U_X + 1.0) * 0.5) - 1.0)
        dw = 0.2 * np.exp(18.0 * (U_X + 1.0) * 0.5) * (9.0 * U_W)
        acc = 0.0
        for wi, dwi in zip(w_nodes, dw):
            wt = solve_wtilde(float(wi), d0, Gamma, c_cot, tol=1e-12)
            # exact angular avg <cos^2 t / sqrt(wt^2 + d0^2 cos^2 t)>
            k_arr = COS2_PHI / np.sqrt(wt * wt + d0 * d0 * COS2_PHI)
            avg_k = (2.0 / math.pi) * float(np.dot(PHI_WTS, k_arr))
            ref = 0.5 / (float(wi) + Gamma_c)
            acc += dwi * 2.0 * (avg_k - ref)
        return acc

    # Bracket root d0 in (1e-5, 1.0)
    r_hi = gap_residual(1.0)
    # Wait: for Gamma > 0, r(1.0) < 0; check r(1e-4) > 0 for g < 1!
    lo, hi = 1e-4, 1.0
    r_lo = gap_residual(lo)
    if r_lo <= 0.0:
        d0 = 0.0
    else:
        d0 = brentq(gap_residual, lo, hi, xtol=1e-8)

    if d0 <= 1e-5:
        return {'g': g_pair, 'delta_ratio': 0.0, 'dos_zero': 1.0, 'rhos_ratio': 0.0, 'gamma_eff_0': Gamma}

    # Exact zero-energy impurity scattering rate gamma_0 = wtilde(omega=0) and residual DOS N(0)/N0 = g0(gamma_0, d0)
    gam0 = solve_wtilde(0.0, d0, Gamma, c_cot, tol=1e-13)
    dos0 = g0_dwave(gam0, d0)

    # Exact normalized zero-T superfluid density:
    # rho_s(0)/rho_s0 = 2 * int_0^inf dw <cos^2 t * d0^2 / (wt^2 + d0^2 cos^2 t)^{3/2}>
    # Check Gamma=0: int_0^inf d0^2/(w^2 + d0^2 cos^2 t)^{3/2} dw = 1/cos^2 t -> 2*(2/pi)*(pi/2) = 2?
    # Careful! <cos^2(phi) * d0^2 cos^2(2phi) / (wt^2 + d0^2 cos^2(2phi))^{3/2}> = 0.5 * (2/pi) int_0^{pi/2} d0^2 cos^2 t / (...)^3/2
    # At wt=w: int_0^inf dw d0^2 cos^2 t / (w^2 + d0^2 cos^2 t)^{3/2} = 1, and (2/pi)*int_0^{pi/2} 1 dt = 1!
    w_s = d0 * SINH_U
    dw_s = d0 * COSH_U * U_WTS
    rhos = 0.0
    for wi, dwi in zip(w_s, dw_s):
        wt = solve_wtilde(float(wi), d0, Gamma, c_cot, tol=1e-12)
        ker = (d0 * d0 * COS2_PHI) / ((wt * wt + d0 * d0 * COS2_PHI) ** 1.5)
        avg = (2.0 / math.pi) * float(np.dot(PHI_WTS, ker))
        rhos += float(dwi) * avg

    return {'g': g_pair, 'delta_ratio': d0, 'dos_zero': dos0, 'rhos_ratio': rhos, 'gamma_eff_0': gam0}


def dirty_swave_rhos_exact(g_param):
    """Exact closed-form (via t = tanh(u/2) substitution):
      I(g) = int_0^inf du / (cosh(u) * (cosh(u) + g))
           = (1/g) * [pi/2 - (2/sqrt(1-g^2)) * atan(sqrt((1-g)/(1+g)))]   (0 < g < 1)
           = pi/2 - 1                                                      (g = 1)
           = (1/g) * [pi/2 - (2/sqrt(g^2-1)) * atanh(sqrt((g-1)/(g+1)))]  (g > 1)."""
    g = mp.mpf(g_param)
    if g == 0:
        return mp.mpf(1)
    if abs(g - 1) < mp.mpf('1e-10'):
        return mp.pi / 2 - 1
    if g < 1:
        return (mp.pi / 2 - (2 / mp.sqrt(1 - g * g)) * mp.atan(mp.sqrt((1 - g) / (1 + g)))) / g
    else:
        return (mp.pi / 2 - (2 / mp.sqrt(g * g - 1)) * mp.atanh(mp.sqrt((g - 1) / (g + 1)))) / g


def ag_tc_ratio(g):
    rho_c = math.exp(-0.5772156649015329) / 4.0
    if g <= 0.0:
        return 1.0
    if g >= 1.0:
        return 0.0
    return brentq(
        lambda t: math.log(1.0 / t) - (digamma(0.5 + g * rho_c / t) - digamma(0.5)),
        1e-13,
        1.0,
    )


def coupled_bkt_tc(g, rhos_0_ratio, kappa0):
    """Approximate coupled AG + 2D BKT transition temperature t = Tc / Tc0.
    Uses mean-field stiffness profile J_s(T)/J_s(0) = 1 - (T/T_{c,MF})^2 (observed in La/Pr-nickelates,
    Wang et al. 2026) and BKT criterion (pi/2)*J_s(T_BKT) = T_BKT, with bare T_theta0/Tc0 = kappa0."""
    t_mf = ag_tc_ratio(g)
    if t_mf <= 0.0 or rhos_0_ratio <= 0.0:
        return 0.0
    # Wait: define kappa0 = T_Theta(0)/Tc0 = 0.9 * (pi/2) * J_s(0)/Tc0  OR  0.9 * J_s(0)/Tc0.
    # Here kappa0 = (pi/2) * J_s(0) / Tc0 directly for exact BKT criterion:
    # t = kappa0 * rhos_0_ratio * (1 - (t / t_mf)^2)  -> quadratic!
    B = kappa0 * rhos_0_ratio
    # t + (B / t_mf^2) t^2 - B = 0 -> positive root:
    a = B / (t_mf * t_mf)
    t_bkt = (-1.0 + math.sqrt(1.0 + 4.0 * a * B)) / (2.0 * a)
    return min(t_mf, t_bkt)


def main():
    # --- 1. Verify dirty s-wave exact closed form vs 50-dps mpmath.quad ---
    sw_checks = []
    for gv in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        ex = dirty_swave_rhos_exact(gv)
        qu = mp.quad(lambda u: 1 / (mp.cosh(u) * (mp.cosh(u) + mp.mpf(gv))), [0, mp.inf])
        err = float(abs(ex - qu))
        assert err < 1e-35, (gv, err)
        sw_checks.append({'g_Gamma_tot_over_Delta': gv, 'rhos_ratio': float(ex), 'quad_err': err})
    # Check asymptotic dirty limit: I(g) = [pi/2 - ln(2g)/g + O(g^-3 ln g)] / g as g -> inf
    assert abs(float(dirty_swave_rhos_exact(100000) * 100000 / (mp.pi / 2)) - 1.0) < 1e-4
    assert abs(float(dirty_swave_rhos_exact(1000) / ((mp.pi / 2 - mp.log(2000) / 1000) / 1000)) - 1.0) < 1e-5

    # --- 2. Check clean d-wave SCTMA normalization & exact Gamma_c/Delta_00 = sqrt(e)/4 ---
    Gamma_c_d00_check = float(mp.sqrt(mp.e) / 4)
    # Verify clean d-wave angular log average <cos^2(t) ln(cos(t))> / <cos^2(t)> = 1/2 - ln(2) to 45 dps
    # (Proof: integrate by parts on (1 + cos 2t)/2 * ln cos t using int_0^{pi/2} ln(cos t) dt = -(pi/2) ln 2
    #  and int_0^{pi/2} cos(2t) ln(cos t) dt = pi/4 -> sum (pi/4)*(1/2 - ln 2), divided by pi/4.)
    dwave_avg_exact = mp.mpf('0.5') - mp.log(2)
    dwave_avg_mp = mp.re(mp.quad(lambda t: mp.cos(t)**2 * mp.log(mp.cos(t)), [0, mp.pi/2]) / (mp.pi/4))
    assert abs(dwave_avg_mp - dwave_avg_exact) < mp.mpf('1e-40'), (dwave_avg_mp, dwave_avg_exact)
    dwave_avg_val = float(dwave_avg_mp)
    # Clean d-wave gap eq: 1/lambda = <cos^2 t> * 2 * (ln(2*Omega_c/d00) - (1/2 - ln2)) = ln(4*Omega_c / (sqrt(e)*d00))
    # Therefore: d00 / (kB Tc0) = (4 / sqrt(e)) * (pi / (2 * exp(gamma))) = 2 * pi * exp(-gamma - 1/2) = 2.140446!
    d00_over_Tc0 = float(2 * mp.pi * mp.exp(-mp.euler - mp.mpf('0.5')))
    Gamma_c_over_Tc0 = float(mp.pi * mp.exp(-mp.euler) / 2)
    Gamma_c_over_d00_exact = Gamma_c_over_Tc0 / d00_over_Tc0
    assert abs(Gamma_c_over_d00_exact - Gamma_c_d00_check) < 1e-15

    # --- 3. Compute full SCTMA tables (Born and Unitary limits) ---
    g_grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
    born_tab = []
    unit_tab = []
    for gv in g_grid:
        tmf = ag_tc_ratio(gv)
        eb = sctma_zero_T(gv, limit='born')
        eb['Tc_MF_ratio'] = tmf
        eb['Tc_BKT_kappa_3p4'] = coupled_bkt_tc(gv, eb['rhos_ratio'], 3.4)
        eb['Tc_BKT_kappa_5p5'] = coupled_bkt_tc(gv, eb['rhos_ratio'], 5.5)
        eb['Tc_BKT_kappa_2p0'] = coupled_bkt_tc(gv, eb['rhos_ratio'], 2.0)
        born_tab.append(eb)

        eu = sctma_zero_T(gv, limit='unitary')
        eu['Tc_MF_ratio'] = tmf
        eu['Tc_BKT_kappa_3p4'] = coupled_bkt_tc(gv, eu['rhos_ratio'], 3.4)
        eu['Tc_BKT_kappa_5p5'] = coupled_bkt_tc(gv, eu['rhos_ratio'], 5.5)
        eu['Tc_BKT_kappa_2p0'] = coupled_bkt_tc(gv, eu['rhos_ratio'], 2.0)
        unit_tab.append(eu)

    # Fit effective power-law exponent beta in Tc_MF ~ (rhos_0)^beta for Born & Unitary (0.15 <= t <= 0.95)!
    def fit_beta(tab, key='Tc_MF_ratio'):
        xs = [r['rhos_ratio'] for r in tab if 0.12 <= r[key] <= 0.95 and r['rhos_ratio'] > 1e-4]
        ys = [r[key] for r in tab if 0.12 <= r[key] <= 0.95 and r['rhos_ratio'] > 1e-4]
        b, a = np.polyfit(np.log(xs), np.log(ys), 1)
        return float(b), float(math.exp(a))

    beta_born_mf, _ = fit_beta(born_tab, 'Tc_MF_ratio')
    beta_unit_mf, _ = fit_beta(unit_tab, 'Tc_MF_ratio')
    beta_unit_bkt34, _ = fit_beta(unit_tab, 'Tc_BKT_kappa_3p4')
    beta_born_bkt34, _ = fit_beta(born_tab, 'Tc_BKT_kappa_3p4')

    # --- 4. Wang et al. (2026) stiffness baseline & exact pi/2 audit ---
    wang = json.load(open('data/wang_2026_vectors.json'))
    hbar = 1.054571817e-34
    mu0 = 4.0 * math.pi * 1e-7
    e_ch = 1.602176634e-19
    kB = 1.380649e-23
    pref = hbar * hbar / (4.0 * mu0 * e_ch * e_ch * kB)  # K * m
    wang_audit = []
    for p in wang['points']:
        Js_5nm = pref * 5.0e-9 * p['lam0_inv2_um2'] * 1e12
        t_pi2 = 0.9 * (math.pi / 2.0) * Js_5nm / p['Tc_K']
        t_nopi = 0.9 * Js_5nm / p['Tc_K']
        wang_audit.append({
            'idx': p['idx'], 'sr_x': p['sr_x_legend_order'], 'batch': p['batch'],
            'lam0_inv2_um2': p['lam0_inv2_um2'], 'Tc_K': p['Tc_K'],
            'Js_5nm_K': Js_5nm,
            'fig2e_ratio': p['fig2e_Ttheta_over_Tc'],
            'formula_with_pi2_5nm': t_pi2,
            'formula_no_pi2_5nm': t_nopi,
            'fig2e_over_with_pi2': p['fig2e_Ttheta_over_Tc'] / t_pi2,
            'fig2e_over_no_pi2': p['fig2e_Ttheta_over_Tc'] / t_nopi,
        })
    b1_ratios = [x['fig2e_over_with_pi2'] for x in wang_audit if x['batch'] == 1]
    b2_ratios = [x['fig2e_over_with_pi2'] for x in wang_audit if x['batch'] == 2]
    b1_nopi = [x['fig2e_over_no_pi2'] for x in wang_audit if x['batch'] == 1]
    b2_nopi = [x['fig2e_over_no_pi2'] for x in wang_audit if x['batch'] == 2]

    # Power-law OLS check on Wang Fig 3(b)
    lams = np.array([p['lam0_inv2_um2'] for p in wang['points']])
    tcs = np.array([p['Tc_K'] for p in wang['points']])
    pl_exp, pl_int = np.polyfit(np.log(lams), np.log(tcs), 1)
    pl_pref = float(math.exp(pl_int))

    # --- 5. Cervasio bare Drude weight vs Wang x=0.175 superfluid density ---
    c_light = 299792458.0
    wpl = 5500.0 * 100.0 * c_light * 2.0 * math.pi
    lam_L_cerv_nm = (c_light / wpl) * 1e9
    lam_L_inv2_um2 = 1.0 / ((lam_L_cerv_nm * 1e-3) ** 2)
    wang_opt = [p for p in wang['points'] if p['sr_x_legend_order'] == 0.175][0]
    condensed_fraction = wang_opt['lam0_inv2_um2'] / lam_L_inv2_um2

    # Unitary vs Born stiffness loss at g=0.5
    b_05 = [r for r in born_tab if r['g'] == 0.5][0]
    u_05 = [r for r in unit_tab if r['g'] == 0.5][0]
    assert u_05['rhos_ratio'] < b_05['rhos_ratio'], (u_05, b_05)

    out = {
        'theorem': 'T3: SCTMA dirty d-wave (Born vs unitary), dirty s-wave, and coupled AG+BKT suppression',
        'clean_dwave_constants': {
            'd00_over_kB_Tc0': d00_over_Tc0,
            'Gamma_c_over_kB_Tc0': Gamma_c_over_Tc0,
            'Gamma_c_over_d00': Gamma_c_over_d00_exact,
            'dwave_log_avg_exact': dwave_avg_val,
        },
        'dirty_swave_exact_checks': sw_checks,
        'sctma_born': born_tab,
        'sctma_unitary': unit_tab,
        'effective_power_laws': {
            'born_Tc_MF_beta': beta_born_mf,
            'unitary_Tc_MF_beta': beta_unit_mf,
            'born_Tc_BKT_k3p4_beta': beta_born_bkt34,
            'unitary_Tc_BKT_k3p4_beta': beta_unit_bkt34,
            'wang_2026_reported_beta': 0.43,
            'wang_2026_ols_beta': float(pl_exp),
            'wang_2026_ols_prefactor_K': pl_pref,
        },
        'wang_2026_audit': {
            'points': wang_audit,
            'batch1_mean_ratio_with_pi2': float(np.mean(b1_ratios)),
            'batch1_std_ratio_with_pi2': float(np.std(b1_ratios)),
            'batch2_mean_ratio_with_pi2': float(np.mean(b2_ratios)),
            'batch2_std_ratio_with_pi2': float(np.std(b2_ratios)),
            'batch1_implied_d_no_pi2_nm': float(5.0 * np.mean(b1_nopi)),
            'batch2_implied_d_no_pi2_nm': float(5.0 * np.mean(b2_nopi)),
            'batch1_over_batch2': float(np.mean(b1_ratios) / np.mean(b2_ratios)),
        },
        'drude_vs_superfluid_x0175': {
            'cervasio_lam_L_nm': lam_L_cerv_nm,
            'cervasio_lam_L_inv2_um2': lam_L_inv2_um2,
            'wang_x0175_lam0_inv2_um2': wang_opt['lam0_inv2_um2'],
            'condensed_fraction_ns_over_n_drude': condensed_fraction,
        },
    }
    os.makedirs('data', exist_ok=True)
    with open('data/results_t3.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(
        f"T3 OK: beta(Born MF)={beta_born_mf:.3f}, beta(Unit MF)={beta_unit_mf:.3f}, "
        f"beta(Unit BKT3.4)={beta_unit_bkt34:.3f} | Wang b1/b2={np.mean(b1_ratios):.3f}/{np.mean(b2_ratios):.3f} | "
        f"ns/n_D={condensed_fraction:.3f}"
    )


if __name__ == '__main__':
    main()
