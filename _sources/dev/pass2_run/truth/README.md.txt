# Pass 2: truth of the FLAMINGO halos with the corrected bulk velocity

Release `truth-pass2-fixed-2026-12-03`.

The FLAMINGO ingest stored SOAP's `CentreOfMassVelocity` as the bulk velocity of a halo in km/s. SOAP stores a
comoving velocity (physical = stored x scale factor), so the bulk velocity was (1 + z) too large. The code is fixed
in commit e3bccce (CHANGELOG, "The bulk velocity of FLAMINGO halos"). The cubes and the view folders of the release
`views-pass2-2026-11-29` are not rewritten; this release holds the recomputed truth instead. The package does the same
with `tngxmm sim recompute-truth` (node `analysis.recompute_truth`, `tngxmm.sim.truth_recompute`); on 12 halos it
gives the released truth columns and profile datasets exactly.

| File | Content |
|---|---|
| `truth_pass2_fixed.tar` | `flamingo_l1m8/<snap>/<halo>/truth_profile.h5` for the 4,915 halos, replacing the file of the same name in a view's halo folder |
| `truth_columns_pass2_fixed.csv` | the truth columns of `obs_meta.json` for all 29,490 views (keys `snap`, `halo_id`, `view`), recomputed |
| `recompute_truth.py` | the script that made both from the cubes |

What changed, on 40 views a snapshot (new / old, median):

| z | sigma_r at R500c | beta at R500c | thermal + kinetic mass (`m500_hse_thkin_vol_msun`) |
|---|---|---|---|
| 0.1 | 0.993 | 1.012 | 0.999 |
| 0.5 | 0.940 | 1.039 | 0.980 |
| 1.0 | 0.890 | 1.191 | 0.906 |
| 1.5 | 0.869 | 1.242 | 0.809 |

Changed columns: `sigma_r_r500c_km_s`, `beta_r500c`, `m500_hse_thkin_vol_msun`, `mhse_thkin_vol_r500c_over_m500c`.
Every other column is identical to the value in `obs_meta.json`: the thermal estimators (the headline included)
and the Pearce et al. estimators. The mock images and the fits do not depend on the bulk velocity. Pass 1 has not
been recomputed.

## Columns of `truth_columns_pass2_fixed.csv`

All at the redshift the view is observed at (`z_obs`), masses in Msun. The definitions are in the module docstring
of `src/tngxmm/sim/compute_hse_mass.py` and in `docs/definitions.md`.

* `m500c_zobs_msun`, `r500c_zobs_kpc`: the true mass and radius at 500 times the critical density of `z_obs`. This
  is the true mass a fitted mass is compared with. `m500c_particles_msun`: the same sum from the particles of the
  cube, a check.
* Hydrostatic masses of the simulation, three columns an estimator `<e>`: `m500_hse_<e>_msun` (the hydrostatic
  mass inside its own R500), `mhse_<e>_r500c_over_m500c` (the hydrostatic mass inside the true R500c over the true
  mass) and `mu_hse_<e>` (the mean molecular weight the estimator assumes). The estimators:
  * `barnes21`, `barnes21_xcut`, `barnes21_tsl`: Barnes et al. (2021), mass-weighted temperature of all gas, of
    the X-ray emitting gas, and the spectroscopic-like temperature;
  * `barnes21_nosf_fit_mu`: the headline. Barnes et al. with fitted profiles, without star-forming gas, and with
    the thermal pressure of every particle as simulated;
  * `pearce20_th`, `pearce20_thkin`, `pearce20_thkin_sig3d`: Pearce et al. (2020), thermal, and thermal plus
    kinetic with two forms of the velocity dispersion;
  * `th_vol`, `th_med`, `thkin_vol`: from the pressure profile directly (volume-weighted, median, and with the
    kinetic term);
  * `x_tsl_nemed`, `x_tmw_nemed`, `x_tsl_nevol`, `x_tsl_nemed_mu0641`: X-ray-like estimators on the hot gas (above 5.5 MK, not star-forming) from a temperature
    (spectroscopic-like or mass-weighted) and a density profile (median or volume-weighted), the last with the
    molecular weight of the fitter;
  * `barnes21_mock`, `x_tsl_nemed_mock`, `x_tmw_nemed_mock`: the same on the gas that the mock emits from.
* `m500c_hse_msun`: the headline hydrostatic mass (`hse_headline` names its estimator, `barnes21_nosf_fit_mu` on
  every row). `hse_fit_ok_barnes21_nosf_fit_mu`: its two profile fits converged. `hse_crossing`: how often the
  hydrostatic mass profile falls through 500 times the critical density beyond 0.4 R500c: `single` (29,454
  views), `multiple` (30; the innermost is taken) or `fit-failed` (6 views, no headline mass).
* Temperatures inside R500c in keV: `t_sl_r500c_kev`, `t_mw_r500c_kev`, `t_mw_r500c_all_gas_kev`,
  `t_sl_r500c_xcut_kev`, `t_ew_kev`; `t_sl_valid` (the spectroscopic-like weight is defined at that temperature).
* `mu_hot_r500c`, `beta_r500c` (velocity anisotropy at R500c), `sigma_r_r500c_km_s`.

Four columns are empty on every row because their estimator has no single molecular weight:
`mu_hse_barnes21_nosf_fit_mu` (each particle's own), `mu_hse_th_vol`, `mu_hse_th_med` and `mu_hse_thkin_vol`
(the pressure comes from the internal energy, no molecular weight is needed).
