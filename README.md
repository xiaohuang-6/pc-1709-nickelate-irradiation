# PC-1709: Disorder, Phase Stiffness, and Inhomogeneity in Electron-Irradiated Infinite-Layer Nickelates

**Status:** **Partial result** toward [PC-1709 (`PC-001709`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1709): *"What controls the loss of superconductivity in irradiated infinite-layer nickelates?"*

This problem is explicitly marked *Needs experiment* on Physics Commons: distinguishing pair breaking, phase fluctuations, and spatial inhomogeneity with full certainty requires new simultaneous transport and superfluid-stiffness measurements on the same irradiated film across multiple doses. Accordingly, this repository does **not** claim an experimental resolution. Instead, it delivers:

1. **Five certified analytical and numerical theorems** (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb intervals, `mpmath 1.4.1`), backed by exact PDF vector extraction of all six irradiated $\mathrm{Nd}_{0.825}\mathrm{Sr}_{0.175}\mathrm{NiO}_2$ films (`S1–S6`) from Ranna et al. (*Phys. Rev. Lett.* **135**, 126501, 2025; `arXiv:2506.09543v1`) and all ten dopings across the $\mathrm{Nd}_{1-x}\mathrm{Sr}_x\mathrm{NiO}_2$ superconducting dome from Wang et al. (`arXiv:2603.05606v2`; published `doi:10.1103/25gn-bfgw`).
2. **An independent zero-warning ISO C++17 cross-check** (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, zero external dependencies) including 128-point Gauss–Legendre dirty $d$-wave SCTMA quadrature and a deterministic 200,000-trial SplitMix64 likelihood-ratio Monte Carlo.
3. **A dynamic primary-source audit** (`scripts/audit_literature.py`, zero hardcoded `verified`/`confirmed` booleans) splitting `12` `checked_by_calculation` checks (**`6` programmatically flagged**) from `13` `manual_reading_only` checks across all three card sources and supporting preprints/DOIs.
4. **Three verified PNG figures** (`figures/fig1_scale_invariant_collapse.png`, `figures/fig2_sctma_and_bkt.png`, `figures/fig3_inhomogeneity_and_design.png`), **`36/36` adversarial tamper tests**, literal `exit 2` refusal of `python3 -O` and `PYTHONOPTIMIZE=1`, SHA-256 `manifest.json`, and double-run byte-identical determinism on Slurm.

## Key findings

- **Conductance-factor cancellation in $\Theta_\rho$ (Theorem 2 — relative to $\Delta\rho_0$ only; raw dose fits better):** Forming $\Theta_\rho \equiv \rho_0 / (\partial\rho/\partial T)$ identically cancels any multiplicative factor $G(D) = \epsilon_0 \omega_{pl,\mathrm{eff}}^2(D)$ within a film and across films sharing a common $\alpha_P$. Relative to raw $\Delta\rho_0$ (`R^2_AG = -0.5394`, Tobit NLL `+101.34`, `S2`/`S1` ratio `9.62x`; `S6`/`S1` `10.40x`), $\Delta\Theta_\rho$ narrows `S2`/`S1` to `1.133x` (`82.77 K` vs `93.81 K`) and improves `R^2_AG` to `+0.4178` (Tobit NLL `+23.52`; excl. `S4`: `+0.5471`, `+4.63`). **However, raw electron dose remains substantially better** (`R^2_AG = +0.7431`, Tobit NLL `-6.44`; excl. `S4`: `+0.9496`, `-10.76`), and implied $\alpha_P$ varies `4.02x` across films (`0.150–0.602`; `2.97x` excl. `S4`), so $\Delta\Theta_\rho$ is **not** a universal single-variable collapse. Outlier `S4` also reverses the $\Delta\Theta_\rho$ Tobit ranking (`AG +23.52` vs `Dirty-s/EK +12.61` all-6; `AG +4.63` vs `Dirty-s/EK +12.48` excl. `S4`), whereas on `dose` AG decisively beats `Dirty-s/EK` (`-6.44` vs `+11.66` all-6). Homogeneous 2D Finkel'stein localization is quantitatively ruled out (`T_c/T_c0 = 0.9864` at `S1` `8 C/cm^2`, `R_sq = 390 Ohm/sq`; pristine `S6` has `1974 Ohm/sq` yet `T_c = 14.11 K`).
- **SCTMA dirty $d$-wave stiffness and coupled AG+BKT (Theorem 3):** Unitary $t$-matrix scattering suppresses zero-$T$ superfluid density steeply ($\rho_s/\rho_{s0} = 0.4126$ at $g = 0.5$, effective $T_{c,\mathrm{MF}} \propto (\lambda_0^{-2})^{0.625}$, vs Born $0.6900$ and $\beta = 0.833$). Anchoring to Wang et al.'s `x = 0.175` film (`lam0^-2 = 1.7198 um^-2`, `T_c = 13.897 K`) leaves only `14.4%` of Cervasio et al.'s room-$T$ bare Drude weight (`lam_L^-2 = 11.942 um^-2`).
- **Transition-width variance bound, D-optimal optimization, and profiled LRT (Theorems 4–5):** Ranna's `S1` stays flat (`max w/w0 = 1.057`, implying $\eta = \sigma_\Gamma/\Gamma \le 0.0366$ at 10% width tolerance), whereas `S2` (`1.476`), `S4` (`1.754`), `S5` (`1.263`), and `S6` (`1.679`) broaden markedly. Transport $T_c$ alone (`Design A`, 4 doses) is rank-deficient (`rank = 2`, `Z_prof = 0.00` on Born→Unit. and Inhom.→Unit.). True Kiefer–Wolfowitz-certified exact D-optimal optimization (`g_max = 0.96`, unbounded width law, PCHIP SCTMA) yields **`29.01x`** vs uniform `Design C (<=0.92)` (**`10.03x`** from moving only `0.92->0.96`, **`15.14x`** legacy hand-picked, **`1.92x`** opt/hand, **`2.94x`** vs uniform `<=0.96`, KW D-efficiency `0.9900`) — and drops sharply under relative FWHM noise (`57x` smaller det) or saturated `w<=2` (`334x` smaller det). Using the derived Theorem-3 dirty-$s$/EK model (`r_s(gtilde_0(1+g/g_EK))/r_s(gtilde_0)`) and profiling all unknown nuisance parameters withdraws legacy fixed-parameter `9.12–125.1 sigma` claims: on uniform `Design C`, `Z_prof` gives `Born->Unit = 13.28`, `BKT->Unit = 8.72`, `Unit->DS/EK = 14.72`, `DS/EK->Born = 5.38`, `DS/EK->BKT = 4.39` (`min = 4.39`), while `D_opt` shifts leverage to `Inh->Unit = 173.69` (`min = 3.27` on `DS/EK->Born`).
- **Primary-source audit flags (`6/12`):** `AUD-02` (`arXiv:2603.05606v2` Fig. 2(e) plots $T_\Theta/T_c = 3.399$ vs $6.175$ from text formula $0.9(\pi/2)J_s(0)$ at $d = 5\text{ nm}$; two discrete batches with ratios `0.551` and `0.597`, matching $0.9 J_s(0)$ without $\pi/2$ at $d \approx 4.33, 4.69\text{ nm}$), `AUD-04` (`arXiv:2506.09543v1` fn [60] $\ell_{\mathrm{crit}} = 31.93\text{ \AA}$ corresponds to $\xi_0 = 8.38\text{–}10.16\text{ \AA}$, not $33\text{ \AA}$), `AUD-05` (`delta T_c` broadens 26–75% in `S2/S4/S5/S6`), `AUD-06` (`S4` `0.74 C/cm^2` missing from both slope panels), `AUD-07` (`13.33x` `C` discrepancy vs `1.133x` in $\Delta\Theta_\rho$), and `AUD-11` (Finkel'stein 2D localization falsification).

## Layout

- `proof.md` — full derivations, tables, audit summary, and embedded figures
- `data/` — vector-extracted datasets (`ranna_2025_vectors.json`, `wang_2026_vectors.json`, `li_2026_params.json`) and generated certified outputs (`results_t1..t5.json`, `audit_report.json`, `cpp_crosscheck.json`, `tamper_report.json`)
- `scripts/` — theorem solvers, dynamic audit, figure generator, C++ cross-check driver, 36 tamper tests, hygiene validator, SHA-256 manifest verifier
- `cpp/verify_pc1709.cpp` — independent zero-dependency ISO C++17 verifier
- `figures/` — 3 PNG figures
- `trace/events.jsonl` and `log.md` — redacted provenance log and chronological bug-catch record
- `verify.sh` — end-to-end verification script (refuses `python3 -O` and `PYTHONOPTIMIZE=1` with exit `2`)

## Reproduction

```bash
./verify.sh
```

No primary PDFs, `.tex` sources, or publisher XML files are redistributed in this repository.

## License

Code is licensed under **Apache-2.0**. Original text, proofs, figures, and derived JSON datasets are licensed under **CC BY 4.0**.
