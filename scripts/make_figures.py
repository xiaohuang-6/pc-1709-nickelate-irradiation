#!/usr/bin/env python3
"""Generate publication-quality PNG figures for PC-1709 from verified JSON outputs."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma

plt.rcParams.update({
    'font.size': 10,
    'axes.linewidth': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'legend.frameon': False,
})


def ag_t(g):
    rho_c = math.exp(-0.5772156649015329) / 4.0
    if g <= 0:
        return 1.0
    if g >= 1:
        return 0.0
    return brentq(lambda t: math.log(1 / t) - (digamma(0.5 + g * rho_c / t) - digamma(0.5)), 1e-12, 1.0)


COLORS = {'S1': '#1f77b4', 'S2': '#d62728', 'S3': '#2ca02c', 'S4': '#9467bd', 'S5': '#ff7f0e', 'S6': '#17becf'}
MARKERS = {'S1': 's', 'S2': 'P', 'S3': 'X', 'S4': 'o', 'S5': 'p', 'S6': '*'}


def main():
    os.makedirs('figures', exist_ok=True)
    t2 = json.load(open('data/results_t2.json'))
    t3 = json.load(open('data/results_t3.json'))
    t4 = json.load(open('data/results_t4.json'))
    t5 = json.load(open('data/results_t5.json'))
    wang = json.load(open('data/wang_2026_vectors.json'))

    # --- Figure 1: Scale-invariant collapse ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=160)
    rows = t2['all_rows']
    for s in ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']:
        sr = [r for r in rows if r['sample'] == s]
        dr = [r['drho0'] for r in sr]
        tr = [r['Tc_ratio'] if not r['censored'] else 0.015 for r in sr]
        axes[0].plot(dr, tr, linestyle=':', color=COLORS[s], alpha=0.6)
        axes[0].scatter(dr, tr, c=COLORS[s], marker=MARKERS[s], s=52, label=s, zorder=3)
        # Censored arrows
        for r in sr:
            if r['censored']:
                axes[0].annotate('', xy=(r['drho0'], 0.0), xytext=(r['drho0'], 0.05),
                                 arrowprops=dict(arrowstyle='->', color=COLORS[s], lw=1.2))
        sr_a = [r for r in sr if r['dTheta_K'] is not None]
        dth = [r['dTheta_K'] for r in sr_a]
        tr_a = [r['Tc_ratio'] if not r['censored'] else 0.015 for r in sr_a]
        axes[1].plot(dth, tr_a, linestyle=':', color=COLORS[s], alpha=0.6)
        axes[1].scatter(dth, tr_a, c=COLORS[s], marker=MARKERS[s], s=52, label=s, zorder=3)
        for r in sr_a:
            if r['censored']:
                axes[1].annotate('', xy=(r['dTheta_K'], 0.0), xytext=(r['dTheta_K'], 0.05),
                                 arrowprops=dict(arrowstyle='->', color=COLORS[s], lw=1.2))
        # Panel (c): rho/rho0 vs A/A0
        rr = [r['rho_ratio'] for r in sr_a]
        ar = [r['A_ratio'] for r in sr_a]
        axes[2].plot(ar, rr, linestyle=':', color=COLORS[s], alpha=0.6)
        axes[2].scatter(ar, rr, c=COLORS[s], marker=MARKERS[s], s=52, label=s, zorder=3)

    # Overlay AG and Hyperbolic Dirty-s/EK fits on panel (b)
    xg = np.linspace(0, 120, 200)
    xc_ag = t2['fits_all_6_samples']['dTheta_K']['AG']['tobit_xc']
    xs_hy = t2['fits_all_6_samples']['dTheta_K']['Hyperbolic_DirtyS_EK']['uncensored_xc']
    axes[1].plot(xg, [ag_t(x / xc_ag) for x in xg], 'k-', lw=1.8, label=f'AG Tobit ($\\Delta\\Theta_c$={xc_ag:.0f} K)')
    axes[1].plot(xg, [1.0 / (1.0 + x / xs_hy) for x in xg], 'r--', lw=1.5, label=f'Dirty-$s$/EK ($1/(1+x/{xs_hy:.0f})$)')
    axes[1].axhline(0.4 / 14.5, color='gray', ls='-.', lw=0.8, label='$T_c<0.4$ K bound')

    axes[0].set_xlabel(r'$\Delta\rho_0$ (m$\Omega\cdot$cm)')
    axes[0].set_ylabel(r'$T_c / T_{c0}$')
    axes[0].set_title(r'(a) Raw $\Delta\rho_0$ ($10.4\times$ scatter, $R^2_{\rm AG}=-0.54$)')
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].legend(ncol=2, fontsize=8)

    axes[1].set_xlabel(r'$\Delta\Theta_\rho = \Delta(\rho_0 / [\partial\rho/\partial T])$ (K)')
    axes[1].set_ylabel(r'$T_c / T_{c0}$')
    axes[1].set_title(r'(b) $\Delta\Theta_\rho$ ($R^2_{\rm AG}=+0.42$; raw dose $=+0.74$)')
    axes[1].set_ylim(-0.04, 1.12)
    axes[1].set_xlim(-15, 118)
    axes[1].legend(fontsize=7.2, loc='lower left')

    av = np.linspace(0.8, 8.0, 100)
    axes[2].plot(av, av, 'k--', lw=1.2, label='Pure multiplicative ($\\rho/\\rho_0 = A/A_0$)')
    axes[2].plot(av, 1.65 * av, 'gray', ls=':', lw=1.2, label=r'Critical $\Theta/\Theta_0 = 1.65$')
    axes[2].set_xlabel(r'Slope ratio $A(D) / A(0)$')
    axes[2].set_ylabel(r'Resistivity ratio $\rho_0(D) / \rho_0(0)$')
    axes[2].set_title(r'(c) Multiplicative Drude/geometry scaling')
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig('figures/fig1_scale_invariant_collapse.png', dpi=160)
    plt.close(fig)

    # --- Figure 2: SCTMA Born/Unitary + Wang 2026 comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=160)
    born = t3['sctma_born']
    unit = t3['sctma_unitary']
    gb = [r['g'] for r in born]
    g_smooth = np.linspace(0.0, 1.0, 200)
    axes[0].plot(g_smooth, [ag_t(g) for g in g_smooth], 'k-', lw=1.8, label=r'AG $T_{c,\rm MF}/T_{c0}$')
    axes[0].plot(gb, [r['rhos_ratio'] for r in born], 'b--', lw=1.7, label=r'SCTMA Born $\rho_s(0)/\rho_{s0}$')
    axes[0].plot(gb, [r['rhos_ratio'] for r in unit], 'r-.', lw=1.7, label=r'SCTMA Unitary $\rho_s(0)/\rho_{s0}$')
    axes[0].plot(gb, [r['Tc_BKT_kappa_3p4'] for r in unit], 'g:', lw=2.0, label=r'Coupled AG+BKT ($\kappa_0=3.4$)')
    axes[0].set_xlabel(r'Pair-breaking parameter $g = \Gamma / \Gamma_c$')
    axes[0].set_ylabel('Normalized observable')
    axes[0].set_title(r'(a) Dirty $d$-wave SCTMA vs coupled AG+BKT')
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(fontsize=8)

    # Panel (b): Tc vs lambda_0^-2 (normalized & Wang 2026 overlay)
    lam_opt = 1.7198
    tc_opt = 13.897
    axes[1].plot([r['rhos_ratio'] * lam_opt for r in born], [r['Tc_MF_ratio'] * tc_opt for r in born],
                 'b--', lw=1.7, label=f"Born $\\beta={t3['effective_power_laws']['born_Tc_MF_beta']:.2f}$")
    axes[1].plot([r['rhos_ratio'] * lam_opt for r in unit], [r['Tc_MF_ratio'] * tc_opt for r in unit],
                 'r-.', lw=1.7, label=f"Unitary $\\beta={t3['effective_power_laws']['unitary_Tc_MF_beta']:.2f}$")
    axes[1].plot([r['rhos_ratio'] * lam_opt for r in unit], [r['Tc_BKT_kappa_3p4'] * tc_opt for r in unit],
                 'g:', lw=2.0, label=f"Unit.+BKT $\\beta={t3['effective_power_laws']['unitary_Tc_BKT_k3p4_beta']:.2f}$")
    lx = [p['lam0_inv2_um2'] for p in wang['points']]
    ly = [p['Tc_K'] for p in wang['points']]
    le = [p['lam0_inv2_err'] for p in wang['points']]
    te = [p['Tc_err'] for p in wang['points']]
    axes[1].errorbar(lx, ly, xerr=le, yerr=te, fmt='ko', ms=5, capsize=2, lw=1.0, label='Wang et al. (2026) dome')
    axes[1].scatter([lam_opt], [tc_opt], s=95, facecolors='none', edgecolors='orange', linewidths=2.0, zorder=5, label=r'$x=0.175$ anchor')
    lg = np.linspace(0.15, 2.1, 100)
    axes[1].plot(lg, 10.9 * lg ** 0.43, 'gray', lw=1.0, ls='-', alpha=0.7, label=r'$10.9\,(\lambda_0^{-2})^{0.43}$')
    axes[1].set_xlabel(r'$\lambda_0^{-2}$ ($\mu$m$^{-2}$)')
    axes[1].set_ylabel(r'$T_c$ (K)')
    axes[1].set_title(r'(b) $T_c$ vs superfluid stiffness: SCTMA vs dome data')
    axes[1].set_xlim(0, 2.25)
    axes[1].set_ylim(0, 16.0)
    axes[1].legend(fontsize=7.3, loc='lower right')

    fig.tight_layout()
    fig.savefig('figures/fig2_sctma_and_bkt.png', dpi=160)
    plt.close(fig)

    # --- Figure 3: Transition-width broadening & experimental design ---
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=160)
    sig0_s1 = t4['sample_broadening']['S1']['sig0_frac']
    gg = np.linspace(0.0, 0.94, 200)
    tc_curve = [ag_t(g) for g in gg]
    for eta, ls in [(0.0, 'k-'), (0.05, 'b--'), (0.10, 'c-.'), (0.20, 'm:'), (0.35, 'r--')]:
        ws = []
        for g in gg:
            if g <= 0:
                ws.append(1.0)
            else:
                t_v = ag_t(g)
                rho_c = math.exp(-0.5772156649015329) / 4.0
                u = g * rho_c / t_v
                p1 = (digamma(0.5 + u + 1e-6) - digamma(0.5 + u - 1e-6)) / 2e-6
                slp = g * (rho_c * p1) / (1.0 - u * p1)
                ws.append(math.sqrt(1.0 + (eta * slp / sig0_s1) ** 2))
        axes[0].plot(tc_curve, ws, ls, lw=1.4, label=rf'$\eta={eta:.2f}$')

    for s in ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']:
        pts = t4['sample_broadening'][s]['points']
        axes[0].plot([p['Tc_ratio'] for p in pts], [p['width_ratio'] for p in pts],
                     color=COLORS[s], marker=MARKERS[s], ls='-', ms=6, lw=1.0, label=s)
    axes[0].set_xlabel(r'$T_c / T_{c0}$')
    axes[0].set_ylabel(r'$\delta T_c / \delta T_{c0}$')
    axes[0].set_title(r'(a) Transition broadening vs inhomogeneous AG')
    axes[0].set_xlim(1.03, 0.15)
    axes[0].set_ylim(0.5, 2.2)
    axes[0].legend(ncol=2, fontsize=7.2, loc='upper left')

    # Panel (b): Directed PROFILED LRT Z_prof (sigma) comparison across Designs A, B, C, D_opt
    dkeys = [
        'Design_A_Ranna_S1_Tc_only',
        'Design_B_Transport_Tc_plus_dTc_8doses',
        'Design_C_Uniform_Joint_gmax0p92',
        'Design_D_Opt_Exact_gmax0p96',
    ]
    dlabels = ['A: $T_c$\n(4 doses)', 'B: $T_c+\\delta T_c$\n(8 unif.)', 'C: $+\\lambda_0^{-2}$\n(8 unif. $\\leq$.92)', 'D$_\\mathrm{opt}$: $+\\lambda_0^{-2}$\n(KW opt. $\\leq$.96)']
    pairs = [
        ('H1_PureAG_Born__to__H2_PureAG_Unitary', 'Born$\\to$Unit.'),
        ('H3_Coupled_AG_BKT_k3p4__to__H2_PureAG_Unitary', 'AG+BKT$\\to$Unit.'),
        ('H2_PureAG_Unitary__to__H4_DirtyS_EK', 'Unit.$\\to$Dirty-$s$/EK'),
        ('H5_InhomAG_eta0p20__to__H2_PureAG_Unitary', 'Inhom.$\\to$Unit.'),
    ]
    xp = np.arange(len(dkeys))
    bw = 0.19
    for idx, (pkey, plbl) in enumerate(pairs):
        vals = [max(0.05, t5['designs'][dk]['directed_LRT_Z_profiled'][pkey]) for dk in dkeys]
        axes[1].bar(xp + (idx - 1.5) * bw, vals, width=bw, label=plbl)
    axes[1].axhline(5.0, color='k', ls='--', lw=1.0, label=r'$5\sigma$ threshold')
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(dlabels, fontsize=8.0)
    axes[1].set_ylabel(r'Profiled Asimov LRT $Z_{\rm prof}$ ($\sigma$)')
    axes[1].set_title(r'(b) Profiled distinguishability across designs')
    axes[1].set_yscale('log')
    axes[1].set_ylim(0.1, 260.0)
    axes[1].legend(fontsize=6.9, loc='upper left')

    fig.tight_layout()
    fig.savefig('figures/fig3_inhomogeneity_and_design.png', dpi=160)
    plt.close(fig)
    print('FIGURES OK: wrote 3 PNGs in figures/')


if __name__ == '__main__':
    main()
