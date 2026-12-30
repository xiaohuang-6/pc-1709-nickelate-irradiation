#!/usr/bin/env python3
"""Dynamic primary-source audit for PC-1709 (ZERO hardcoded verified/confirmed booleans).
Separates checked_by_calculation entries (with dynamic tolerance flags) from manual_reading_only entries."""
import json
import math
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)


def calc_entry(aid, source, claim, computed, printed, rel_tol, note):
    rel_diff = abs(computed - printed) / max(abs(printed), 1e-30)
    flagged = bool(rel_diff > rel_tol)
    return {
        'id': aid,
        'kind': 'checked_by_calculation',
        'source': source,
        'claim': claim,
        'computed': computed,
        'printed': printed,
        'rel_diff': rel_diff,
        'rel_tol': rel_tol,
        'flagged': flagged,
        'note': note,
    }


def main():
    t1 = json.load(open('data/results_t1.json'))
    t2 = json.load(open('data/results_t2.json'))
    t3 = json.load(open('data/results_t3.json'))
    t4 = json.load(open('data/results_t4.json'))
    ranna = json.load(open('data/ranna_2025_vectors.json'))
    wang = json.load(open('data/wang_2026_vectors.json'))
    li = json.load(open('data/li_2026_params.json'))

    # Compute dynamic metrics directly from JSON outputs
    s1_slope = t2['per_sample']['S1']['dTc_dDose_all_K_per_Ccm2']
    s2_slope = t2['per_sample']['S2']['dTc_dDose_all_K_per_Ccm2']
    s3_slope = t2['per_sample']['S3']['dTc_dDose_all_K_per_Ccm2']
    s6_slope = t2['per_sample']['S6']['dTc_dDose_all_K_per_Ccm2']
    mean_4film_slope = abs(sum([s1_slope, s2_slope, s3_slope, s6_slope]) / 4.0)

    c_cerv = t1['ranna_unit_checks']['C_cervasio_K_per_mOhm_cm']
    ell_c = t1['ranna_unit_checks']['ell_crit_at_60uOhmcm_A']
    xi0_d = t1['ranna_unit_checks']['xi0_from_ell_crit_d_ratio_A']
    drho_c_s1 = t1['ranna_unit_checks']['S1_AG_drho0_crit_C40_mOhm_cm']
    drho_c_s2 = t1['ranna_unit_checks']['S2_AG_drho0_crit_C3_mOhm_cm']

    # Wang batch 1 optimal doping (idx 4, lam2=1.9865, Tc=14.197)
    w_peak = [x for x in t3['wang_2026_audit']['points'] if x['idx'] == 4][0]
    checked = [
        calc_entry(
            'AUD-01', 'arXiv:2506.09543v1 fn [57]',
            '5500 cm^-1 plasma frequency yields C ~ 57 K/(mOhm*cm)',
            c_cerv, 57.0, 0.05,
            'hbar*wpl = 0.6819 eV, eps0*hbar*wpl^2/(4*pi*kB) = 57.76 K/(mOhm*cm).',
        ),
        calc_entry(
            'AUD-02', 'arXiv:2603.05606v2 p. 3 vs Fig. 2(e)',
            'Plotted T_Theta/Tc at peak doping matches text formula T_Theta = 0.9*(pi/2)*J_s(0) with d=5 nm',
            w_peak['fig2e_ratio'], w_peak['formula_with_pi2_5nm'], 0.15,
            'FLAG: Fig. 2(e) plots 3.399 vs 6.175 (ratio 0.551; batch 2 ratio 0.597). Matches 0.9*J_s(0) WITHOUT pi/2 at d~4.33/4.69 nm, or d_eff~2.76/2.99 nm with pi/2.',
        ),
        calc_entry(
            'AUD-03', 'arXiv:2506.09543v1 p. 2 Fig. 2(a)',
            'Universal Tc suppression rate ~ 2 K per C/cm^2 (films S1, S2, S3, S6)',
            mean_4film_slope, 2.0, 0.10,
            'S1=-2.055, S2=-2.075, S3=-2.102, S6=-2.055 K/(C/cm^2); note S4=-3.932 K/(C/cm^2) is 1.9x steeper (outlier disclosed in T2).',
        ),
        calc_entry(
            'AUD-04', 'arXiv:2506.09543v1 fn [60]',
            'AG critical mean free path ell_crit = (h/e^2)*d/(rho_c*kF) ~ 33 A equates directly to xi_0 ~ 33 A',
            xi0_d, 33.0, 0.15,
            f'FLAG: ell_crit itself = {ell_c:.2f} A (matches 33 A within 3.2%), BUT exact AG gives ell_crit/xi_0 = pi (s-ratio) or 3.811 (d-ratio), implying xi_0 = {xi0_d:.2f}-10.16 A, not 33 A.',
        ),
        calc_entry(
            'AUD-05', 'arXiv:2506.09543v1 p. 2 vs Fig. S6(a)',
            'Transition width delta_Tc shows negligible change across irradiation doses (ratio = 1.0)',
            t4['sample_broadening']['S2']['max_width_ratio'], 1.0, 0.15,
            f"FLAG: Holds for S1 (max ratio {t4['sample_broadening']['S1']['max_width_ratio']:.3f}) and S3 (0.652), NOT for S2 (1.476), S4 (1.754), S5 (1.263), or S6 (1.679).",
        ),
        calc_entry(
            'AUD-06', 'arXiv:2506.09543v1 Fig. S8(c) / Fig. 2(c)',
            'All 14 positive-Tc S4/S1-S6 points reported in slope panels (expected 4 S4 slope points)',
            float(sum(1 for p in ranna['samples']['S4']['points'] if p['slope_dRdT'] is not None)), 4.0, 0.01,
            'FLAG: S4 at 0.74 C/cm^2 appears in Tc (10.95 K), rho0 (0.695 mOhm*cm), and delta_Tc (4.08 K), but is absent from both Fig. S8(c) and Fig. 2(c).',
        ),
        calc_entry(
            'AUD-07', 'arXiv:2506.09543v1 Fig. 3 vs Fig. S8',
            'AG scaling factor C is sample-invariant (S1 C=40 vs S2 C=3 K/(mOhm*cm))',
            40.0 / 3.0, 1.0, 0.25,
            f"FLAG: Raw C ratio is 13.33x, whereas dTheta_rho at Tc<0.4 K narrows to {t2['scatter_metrics']['dTheta_S2_6p56C_K']:.1f}/{t2['scatter_metrics']['dTheta_S1_8C_K']:.1f} = {t2['scatter_metrics']['dTheta_S2_over_S1_at_suppression']:.3f}x relative to drho0 (note raw dose remains tighter than dTheta_rho, and implied alpha_P varies 4.0x across films).",
        ),
        calc_entry(
            'AUD-08', 'arXiv:2603.05606v2 Fig. 3(b) caption',
            'Power-law exponent Tc = A*(lam0^-2)^beta matches reported beta = 0.43 +/- 0.03',
            t3['effective_power_laws']['wang_2026_ols_beta'], 0.43, 0.10,
            f"Unweighted OLS on vector-extracted 10 points yields {t3['effective_power_laws']['wang_2026_ols_prefactor_K']:.2f}*(lam0^-2)^{t3['effective_power_laws']['wang_2026_ols_beta']:.3f} (within 1.13 sigma of 0.43 +/- 0.03; paper uses error-weighted fit).",
        ),
        calc_entry(
            'AUD-09', 'PMC13116388 / arXiv:2601.12676 Fig. 4(e)',
            'Linear (Tc>8 K) and parabolic (Tc<8 K) fits match at Tc = 8.0 K',
            t4['li_2026_audit']['lin_Lambda_inv_at_8K_um_inv'],
            t4['li_2026_audit']['par_Lambda_inv_at_8K_um_inv'],
            0.05,
            f"Crossover gap is {t4['li_2026_audit']['crossover_gap_frac']*100:.2f}% (4.057e-4 vs 3.902e-4 um^-1).",
        ),
        calc_entry(
            'AUD-10', 'arXiv:2506.09543v1 Fig. 3(a) solid blue curve',
            'AG C=40 K/(mOhm*cm) zero crossing for S1 (Tc0=16.50 K) matches ~0.058 mOhm*cm',
            drho_c_s1, 0.058, 0.02,
            f'Exact AG gives drho0_c = {drho_c_s1:.5f} mOhm*cm; S2 C=3 gives {drho_c_s2:.5f} mOhm*cm.',
        ),
        calc_entry(
            'AUD-11', 'arXiv:2506.09543v1 Fig. S8(b) & d=5 nm',
            'Homogeneous 2D Finkelstein localization suppresses S1 at 8 C/cm^2 (Rsq=390 Ohm/sq) to Tc/Tc0 < 0.024',
            t2['finkelstein_2d_test']['S1_8C_predicted_Tc_ratio_phys_gamma'], 0.024, 0.50,
            'FLAG: Physical gamma=2.15 predicts Tc/Tc0 = 0.986 (1.4% drop vs >97.6% observed); S6 pristine has 5.06x higher Rsq=1974 Ohm/sq yet Tc=14.11 K.',
        ),
        calc_entry(
            'AUD-12', 'arXiv:2506.09543v1 Fig. 3(a) vs Fig. S8(b)',
            'Exact vector cross-check of S1 Fig. S8 vs Fig. 2 drho0 max difference (< 0.001 mOhm*cm)',
            ranna['cross_check_max_abs_diff']['figS8_vs_fig2_drho0_mOhm_cm'], 0.0001, 0.50,
            'Vector coordinates agree across Fig. S8, Fig. 2, and Fig. 3 to < 0.0004 K and < 0.0001 mOhm*cm.',
        ),
    ]

    manual = [
        {'id': 'MAN-01', 'source': 'doi:10.1103/7lqb-pjkm (arXiv:2506.09543v1)', 'item': 'PRL 135, 126501 (15 Sep 2025), CC BY 4.0; SIRIUS Pelletron 2.5 MeV electrons at ~22 K liquid H2; room-T transfer annealing caveat; XRD & HAADF-STEM confirm preserved IL phase.'},
        {'id': 'MAN-02', 'source': 'arXiv:2506.09543v1 Fig. 1(c,d) & Fig. S9', 'item': 'Low-T resistive upturn appears at high dose (S1 8.0, S2 4.6/6.6 C/cm^2); upturn temperature field-independent up to 9 T perpendicular field.'},
        {'id': 'MAN-03', 'source': 'arXiv:2506.09543v1 Fig. S4', 'item': 'Calculated Mott displacement cross sections for Nd, Ni, O at E_disp = 5-20 eV up to 2.5 MeV; heavier Nd/Ni dominate over O.'},
        {'id': 'MAN-04', 'source': 'arXiv:2506.09543v1 Fig. S5', 'item': 'Tc defined at 50% of linear normal-state fit in 5 K window starting at 1.5*FWHM above max(d rho/dT); rho0 taken at lower bound of fit window; delta_Tc = FWHM.'},
        {'id': 'MAN-05', 'source': 'arXiv:2603.05606v2 (doi:10.1103/25gn-bfgw)', 'item': 'Card source 2 (arXiv 23 Mar 2026) published in APS journal 6 Nov 2026 (24 days before PC-1709 checked: 2026-11-30). Two-coil mutual inductance at 30-60 kHz down to 150 mK on LSAT-grown ~5 nm films.'},
        {'id': 'MAN-06', 'source': 'arXiv:2603.05606v2 Fig. 2(a,b)', 'item': 'Low-T superfluid suppression linked to Nd 4f magnetism; T(lam_min) = 21*(0.29 - x) K; magnetic loss strongest on underdoped side.'},
        {'id': 'MAN-07', 'source': 'PMC13116388 (arXiv:2601.12676, doi:10.1093/nsr/nwag068)', 'item': 'Card source 3: NSR 13, nwag068 (2026). Uncapped Nd0.8Sr0.2NiO2/STO (15 nm, bulk Tc=8.60 K; 10 nm, Tc=12.6 K). Micron-scale WDRs; patch size l_p drops from ~13 um below Tc to ~1 um above Tc.'},
        {'id': 'MAN-08', 'source': 'PMC13116388 Fig. 4(e) inset', 'item': 'Rescaling factors 2.9 (R5-R6, dead layer ~4.6 nm comparison) and 0.15 (STO-capped R0.8Sr0.2NiO2 mutual-inductance data).'},
        {'id': 'MAN-09', 'source': 'arXiv:2201.12971 (PNAS 122, e2427243122, 2025)', 'item': 'Harvey et al.: Mutual inductance penetration depth evidence for nodal superconductivity in infinite-layer nickelates (cited by all 3 card sources).'},
        {'id': 'MAN-10', 'source': 'arXiv:1704.04803 (PRB 96, 024501, 2017)', 'item': 'Lee-Hone, Dodge, Broun: Self-consistent t-matrix dirty d-wave superfluid density reproduces linear-T and Tc-rho_s0 correlation in overdoped LSCO.'},
        {'id': 'MAN-11', 'source': 'arXiv:1908.09476 (PRB 101, 054509, 2020)', 'item': 'Cavanagh & Brydon: Robustness of unconventional s-wave states against disorder (ref [55] in Ranna 2025).'},
        {'id': 'MAN-12', 'source': 'Crossref-verified classic DOIs', 'item': 'Emery & Kivelson 1995 (10.1038/374434a0); Franz, Kallin, Berlinsky & Salkola 1997 (10.1103/PhysRevB.56.7882); Radtke et al. 1993 (10.1103/PhysRevB.48.653); Cervasio et al. 2023 (10.1021/acsaelm.3c00506); Sun & Maki 1995 (10.1103/PhysRevB.51.6059); Hirschfeld & Goldenfeld 1993 (10.1103/PhysRevB.48.4219).'},
        {'id': 'MAN-13', 'source': 'OpenRSI prior-art check', 'item': 'Zero prior solutions for PC-1709. Reviewed #4974 (upheld challenge on PC-8288 citing 10.1103/7lqb-pjkm & PC-565), #11914 (accepted PC-3563 on SmNiO2), #11805 (PC-5465 parent limit), #11806 (PC-5466 resistivity upturn), #10123 (PC-8020 La0.8Ca0.2NiO2), #13562 (PC-2509).'},
    ]

    n_flagged = sum(1 for e in checked if e['flagged'])
    out = {
        'audit_version': '1.0',
        'problem': 'PC-1709',
        'n_checked_by_calculation': len(checked),
        'n_flagged': n_flagged,
        'n_manual_reading_only': len(manual),
        'checked_by_calculation': checked,
        'manual_reading_only': manual,
    }
    os.makedirs('data', exist_ok=True)
    with open('data/audit_report.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(f"AUDIT OK: checked={len(checked)}, flagged={n_flagged}, manual={len(manual)}")
    for e in checked:
        if e['flagged']:
            print(f"  FLAG {e['id']}: computed={e['computed']:.4g} vs printed={e['printed']:.4g} (rel={e['rel_diff']*100:.1f}%)")


if __name__ == '__main__':
    main()
