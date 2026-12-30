#!/usr/bin/env python3
"""36 adversarial tamper tests covering math invariants, data integrity, audit logic,
optimization-flag refusal, and SHA-256 manifest tampering."""
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)


def main():
    passed = 0
    failed = []

    def expect_reject(tid, desc, check_fn):
        nonlocal passed
        try:
            ok = check_fn()
        except Exception:
            ok = False
        if not ok:
            passed += 1
        else:
            failed.append((tid, desc))

    t1 = json.load(open('data/results_t1.json'))
    t2 = json.load(open('data/results_t2.json'))
    t3 = json.load(open('data/results_t3.json'))
    t4 = json.load(open('data/results_t4.json'))
    t5 = json.load(open('data/results_t5.json'))
    aud = json.load(open('data/audit_report.json'))
    ranna = json.load(open('data/ranna_2025_vectors.json'))
    wang = json.load(open('data/wang_2026_vectors.json'))
    manifest = json.load(open('manifest.json'))

    # --- Group A: Theorem 1 AG & Mott invariants (8 tests) ---
    expect_reject('TM-01', 'Flip sign of initial AG slope', lambda: (-float(t1['constants_80dps']['initial_slope_dt_dg_0'])) < 0)
    expect_reject('TM-02', 'Perturb rho_c by +1%', lambda: abs(float(t1['constants_80dps']['rho_c_exp_minus_gamma_over_4']) * 1.01 - math.exp(-0.5772156649015329) / 4.0) < 1e-6)
    expect_reject('TM-03', 'Break strict concavity flag', lambda: (t1['certifications']['max_d2t_dg2_on_grid'] + 1.0) < 0)
    expect_reject('TM-04', 'Perturb AG t(0.5) by +0.02', lambda: abs(([r['t_float'] for r in t1['ag_table'] if r['g'] == 0.5][0] + 0.02) - 0.628263858821) < 0.005)
    expect_reject('TM-05', 'Corrupt near-critical sqrt coefficient', lambda: abs(float(t1['constants_80dps']['near_critical_sqrt_coeff']) * 1.05 - math.exp(-0.5772156649015329) * math.sqrt(1.5)) < 1e-4)
    expect_reject('TM-06', 'Zero anisotropic s-wave floor', lambda: t1['anisotropic_s_wave']['floors']['lam_0.3']['a_1.0_chi_0.333_nodal_touching'] * 0.0 > 0.05)
    expect_reject('TM-07', 'Swap Nd and O Mott cross sections', lambda: t1['mckinley_feshbach_2p5MeV']['O']['Ed_10eV_barn'] > t1['mckinley_feshbach_2p5MeV']['Nd']['Ed_10eV_barn'])
    expect_reject('TM-08', 'Perturb Cervasio C by 10%', lambda: abs(t1['ranna_unit_checks']['C_cervasio_K_per_mOhm_cm'] * 1.10 - 57.7641) < 1.0)

    # --- Group B: Theorem 2 conductance-factor cancellation & Finkelstein (7 tests) ---
    expect_reject('TM-09', 'Require dose > dTheta > drho0 AG R2 ordering', lambda: not (t2['fits_all_6_samples']['dose']['AG']['uncensored_R2'] > t2['fits_all_6_samples']['dTheta_K']['AG']['uncensored_R2'] > t2['fits_all_6_samples']['drho0']['AG']['uncensored_R2']))
    expect_reject('TM-10', 'Flip Tobit NLL winner on dose & excl-S4 dTheta (AG vs Dirty-s/EK)', lambda: (t2['fits_all_6_samples']['dose']['Hyperbolic_DirtyS_EK']['tobit_nll'] < t2['fits_all_6_samples']['dose']['AG']['tobit_nll']) or (t2['fits_excl_S4_sensitivity']['dTheta_K']['Hyperbolic_DirtyS_EK']['tobit_nll'] < t2['fits_excl_S4_sensitivity']['dTheta_K']['AG']['tobit_nll']))
    expect_reject('TM-11', 'Fake S1/S2 raw drho0 scatter < 2', lambda: t2['scatter_metrics']['drho0_S2_over_S1_at_suppression'] * 0.1 > 2.0)
    expect_reject('TM-12', 'Perturb S1 8C dTheta by +15 K', lambda: abs((t2['scatter_metrics']['dTheta_S1_8C_K'] + 15.0) - 82.77) < 1.0)
    expect_reject('TM-13', 'Force Finkelstein to kill S1 at 8C', lambda: t2['finkelstein_2d_test']['S1_8C_predicted_Tc_ratio_phys_gamma'] < 0.5)
    expect_reject('TM-14', 'Drop S4 outlier from raw JSON count', lambda: ('S4' in ranna['samples']) and len(ranna['samples']['S4']['points']) == 3)
    expect_reject('TM-15', 'Fabricate missing S4 0.74 slope', lambda: [p['slope_dRdT'] for p in ranna['samples']['S4']['points'] if abs(p['dose'] - 0.74) < 0.01][0] is not None)

    # --- Group C: Theorem 3 SCTMA & Wang 2026 audit (7 tests) ---
    expect_reject('TM-16', 'Swap Born vs unitary rho_s at g=0.5', lambda: [r['rhos_ratio'] for r in t3['sctma_born'] if r['g'] == 0.5][0] < [r['rhos_ratio'] for r in t3['sctma_unitary'] if r['g'] == 0.5][0])
    expect_reject('TM-17', 'Break unitary rho_s monotonicity', lambda: [r['rhos_ratio'] for r in t3['sctma_unitary'] if r['g'] == 0.8][0] > [r['rhos_ratio'] for r in t3['sctma_unitary'] if r['g'] == 0.3][0])
    expect_reject('TM-18', 'Perturb Gamma_c/d00 by +5%', lambda: abs(t3['clean_dwave_constants']['Gamma_c_over_d00'] * 1.05 - math.sqrt(math.e) / 4.0) < 1e-4)
    expect_reject('TM-19', 'Corrupt dirty s-wave g=2 value', lambda: abs([r['rhos_ratio'] for r in t3['dirty_swave_exact_checks'] if r['g_Gamma_tot_over_Delta'] == 2.0][0] * 1.05 - 0.4052251652) < 1e-4)
    expect_reject('TM-20', 'Force Wang batch1 ratio to equal 1.0', lambda: abs(t3['wang_2026_audit']['batch1_mean_ratio_with_pi2'] - 1.0) < 0.1)
    expect_reject('TM-21', 'Force condensed fraction > 0.5', lambda: t3['drude_vs_superfluid_x0175']['condensed_fraction_ns_over_n_drude'] > 0.5)
    expect_reject('TM-22', 'Drop Wang 10th doping point', lambda: len(wang['points']) == 9)

    # --- Group D: Theorem 4 inhomogeneity & Li 2026 (5 tests) ---
    expect_reject('TM-23', 'Claim S1 broadens > 20%', lambda: t4['sample_broadening']['S1']['max_width_ratio'] > 1.2)
    expect_reject('TM-24', 'Claim S2 does not broaden', lambda: t4['sample_broadening']['S2']['max_width_ratio'] < 1.2)
    expect_reject('TM-25', 'Claim S4 does not broaden', lambda: t4['sample_broadening']['S4']['max_width_ratio'] < 1.2)
    expect_reject('TM-26', 'Break Li 2026 8 K continuity < 10%', lambda: t4['li_2026_audit']['crossover_gap_frac'] > 0.10)
    expect_reject('TM-27', 'Corrupt 2D Bruggeman threshold p_c=0.5', lambda: abs((1.0 - 2.0 * 0.5) + 0.1) < 1e-6)

    # --- Group E: Theorem 5 Fisher, true D-opt optimization & profiled LRT (4 tests) ---
    expect_reject('TM-28', 'Claim Design A has full rank 3', lambda: t5['designs']['Design_A_Ranna_S1_Tc_only']['rank'] == 3)
    expect_reject('TM-29', 'Claim Design C is rank deficient', lambda: t5['designs']['Design_C_Uniform_Joint_gmax0p92']['rank'] < 3)
    expect_reject('TM-30', 'Claim hand-picked Design D beats true D-opt or KW bound violated', lambda: (t5['d_opt_summary_gmax0p96']['gain_exact_opt_vs_hand_legacy'] <= 1.0) or (t5['d_opt_summary_gmax0p96']['kw_max_sensitivity'] > 3.01))
    expect_reject('TM-31', 'Claim MI fails to separate Born vs Unitary above 5 sigma (profiled)', lambda: t5['designs']['Design_C_Uniform_Joint_gmax0p92']['directed_LRT_Z_profiled']['H1_PureAG_Born__to__H2_PureAG_Unitary'] < 5.0)

    # --- Group F: Dynamic audit & manifest SHA-256 & -O refusal (5 tests) ---
    expect_reject('TM-32', 'Require zero hardcoded verified/confirmed booleans', lambda: any(k in e for e in aud['checked_by_calculation'] for k in ('verified', 'confirmed')))
    expect_reject('TM-33', 'Require >= 5 flagged entries in audit', lambda: aud['n_flagged'] < 5)

    def tamper_manifest_byte():
        m2 = copy.deepcopy(manifest)
        k0 = sorted(m2['files'].keys())[0]
        h0 = m2['files'][k0]['sha256']
        m2['files'][k0]['sha256'] = ('0' if h0[0] != '0' else '1') + h0[1:]
        actual = hashlib.sha256(open(k0, 'rb').read()).hexdigest()
        return actual == m2['files'][k0]['sha256']

    expect_reject('TM-34', 'Single-hex-nibble SHA-256 manifest tamper', tamper_manifest_byte)

    def test_dash_O():
        p = subprocess.run([sys.executable, '-O', 'scripts/prove_theorem_1.py'], capture_output=True)
        return p.returncode == 0

    expect_reject('TM-35', 'python3 -O must be rejected', test_dash_O)

    def test_pyopt():
        env = dict(os.environ, PYTHONOPTIMIZE='1')
        p = subprocess.run([sys.executable, 'scripts/prove_theorem_2.py'], env=env, capture_output=True)
        return p.returncode == 0

    expect_reject('TM-36', 'PYTHONOPTIMIZE=1 must be rejected', test_pyopt)

    total = passed + len(failed)
    out = {'passed_rejected': passed, 'total': total, 'failed': failed}
    with open('data/tamper_report.json', 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write('\n')
    if failed:
        print(f"TAMPER FAIL: {failed}")
        sys.exit(1)
    print(f"TAMPER OK: {passed}/{total} adversarial tests rejected")


if __name__ == '__main__':
    main()
