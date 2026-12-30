#!/usr/bin/env python3
"""Compare independent zero-warning ISO C++17 output against Python theorem JSONs."""
import json
import math
import os
import subprocess
import sys
import tempfile

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)


def main():
    t1 = json.load(open('data/results_t1.json'))
    t2 = json.load(open('data/results_t2.json'))
    t3 = json.load(open('data/results_t3.json'))
    t4 = json.load(open('data/results_t4.json'))
    t5 = json.load(open('data/results_t5.json'))

    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, 'verify_pc1709')
        subprocess.run(
            ['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', 'cpp/verify_pc1709.cpp', '-o', bin_path],
            check=True,
        )
        proc = subprocess.run([bin_path], check=True, capture_output=True, text=True)
        cpp = json.loads(proc.stdout)

    def py_ag(g):
        return [r['t_float'] for r in t1['ag_table'] if abs(r['g'] - g) < 1e-12][0]

    checks = [
        ('T1_ag_0p5', cpp['T1_ag_0p5'], py_ag(0.5), 1e-12),
        ('T1_ag_0p9', cpp['T1_ag_0p9'], py_ag(0.9), 1e-12),
        ('T1_ag_0p995', cpp['T1_ag_0p995'], py_ag(0.995), 1e-11),
        ('T1_mf_Nd_10eV', cpp['T1_mf_Nd_10eV'], t1['mckinley_feshbach_2p5MeV']['Nd']['Ed_10eV_barn'], 1e-11),
        ('T1_mf_Ni_10eV', cpp['T1_mf_Ni_10eV'], t1['mckinley_feshbach_2p5MeV']['Ni']['Ed_10eV_barn'], 1e-11),
        ('T1_mf_O_10eV', cpp['T1_mf_O_10eV'], t1['mckinley_feshbach_2p5MeV']['O']['Ed_10eV_barn'], 1e-11),
        ('T2_fink_s1_8', cpp['T2_fink_s1_8'], t2['finkelstein_2d_test']['S1_8C_predicted_Tc_ratio_phys_gamma'], 1e-13),
        ('T2_s1_dTheta', cpp['T2_s1_dTheta'], t2['scatter_metrics']['dTheta_S1_8C_K'], 1e-11),
        ('T2_s2_dTheta', cpp['T2_s2_dTheta'], t2['scatter_metrics']['dTheta_S2_6p56C_K'], 1e-11),
        ('T2_dTheta_ratio', cpp['T2_dTheta_ratio'], t2['scatter_metrics']['dTheta_S2_over_S1_at_suppression'], 1e-12),
        ('T3_sctma_born_rhos_0p5', cpp['T3_sctma_born_rhos_0p5'], [r['rhos_ratio'] for r in t3['sctma_born'] if r['g'] == 0.5][0], 5e-5),
        ('T3_sctma_unit_rhos_0p5', cpp['T3_sctma_unit_rhos_0p5'], [r['rhos_ratio'] for r in t3['sctma_unitary'] if r['g'] == 0.5][0], 5e-5),
        ('T3_dirty_swave_2p0', cpp['T3_dirty_swave_2p0'], [r['rhos_ratio'] for r in t3['dirty_swave_exact_checks'] if r['g_Gamma_tot_over_Delta'] == 2.0][0], 1e-13),
        ('T4_li_lin_8K', cpp['T4_li_lin_8K'], t4['li_2026_audit']['lin_Lambda_inv_at_8K_um_inv'], 1e-15),
        ('T4_li_par_8K', cpp['T4_li_par_8K'], t4['li_2026_audit']['par_Lambda_inv_at_8K_um_inv'], 1e-15),
        ('T5_Z_theory', cpp['T5_Z_theory'], t5['designs']['Design_B_Transport_Tc_plus_dTc_8doses']['directed_LRT_Z_profiled']['H1_PureAG_Born__to__H4_DirtyS_EK'], 1e-10),
    ]

    max_err_by_thm = {}
    for name, cv, pv, tol in checks:
        rel = abs(cv - pv) / max(1.0, abs(pv))
        thm = name.split('_')[0]
        max_err_by_thm[thm] = max(max_err_by_thm.get(thm, 0.0), rel)
        if rel > tol:
            raise AssertionError(f"C++ mismatch {name}: cpp={cv} py={pv} rel={rel:.3e} > tol={tol:.1e}")
    assert cpp['T3_dirty_swave_gl_err'] < 1e-6, cpp['T3_dirty_swave_gl_err']
    mc_rel = abs(cpp['T5_Z_mc_200k'] - cpp['T5_Z_theory']) / cpp['T5_Z_theory']
    assert mc_rel < 0.01, mc_rel
    assert abs(cpp['T4_bruggeman_p0p25'] - 0.5) < 1e-15

    out = {
        'compiler_flags': '-std=c++17 -O2 -Wall -Wextra -Werror',
        'cpp_outputs': cpp,
        'max_rel_err_by_theorem': max_err_by_thm,
        'T5_Z_mc_rel_err': mc_rel,
        'all_passed': True,
    }
    with open('data/cpp_crosscheck.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    print(
        'CPP17 OK: '
        + ' '.join(f'{k}={v:.2e}' for k, v in sorted(max_err_by_thm.items()))
        + f' T5_MC_rel={mc_rel:.4f}'
    )


if __name__ == '__main__':
    main()
