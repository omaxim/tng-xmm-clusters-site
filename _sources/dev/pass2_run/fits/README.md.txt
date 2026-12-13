# Pass 2: the fits

Release `fits-pass2-2026-11-30`. The hydrostatic fits of the pass-2 mock views, uploaded as they finish.

| File | Content |
|---|---|
| `fits_<piece>_<month day>_<time>.tar` | the folders of the fits of one piece that ended since the upload before: `<name>_pass2/` with `result.json`, `provenance.json`, `chain.hdf5` and `mass_profile_samples.npz` |
| `results_pass2.csv` | one row per finished fit, all pieces; rebuilt from the fit folders from time to time, so it can be behind the archives |
| `build_fit_table.py` | the script the table was made with. The package now makes the same table: `tngxmm massfit fit-table` (node `analysis.fit_table`), for mocks and observations; on the 29,490 fits it gives the columns of this file, the numbers to the last digit of a float |
| `results_all_p15.csv` | the table the fitter wrote after its first 74 fits of p15; superseded by `results_pass2.csv` |

All 29,490 views are fitted. This release reached GitHub's limit of 1,000 files with 26,461 fits in it; the other
3,029 are in the release `fits-pass2-rest-2026-12-06`, one tar per piece, and `index_fits_pass2.tsv` there names
the release of every fit. A piece has 1,843 views (p00 and p01: 1,844). An
archive holds fits of one piece only, and about 85 fits were uploaded in two archives, with the same values.
There is no index of which fit is in which archive.

All fits are made with the code at commit `6c792b9`, preset `v1_flamingo_l1m8_pass2_extra`, the switches in the
column `fitfix`, and the short chains (136 walkers, 150 + 300 steps): the code, switches and chains of the fits of
the real observations (`docs/dev/DECISIONS.md`, "The fits of the real observations that pass 2 is compared with").

## Columns of `results_pass2.csv`

Keys: `image_id` (the key of the images release), `name`, `piece`, `snap`, `halo_id`, `view`. Join the view table
of the images release on `image_id`; the truth is in the release `truth-pass2-fixed-2026-12-03`, keys (`snap`,
`halo_id`, `view`).

The fit, copied from `result.json`: `status` (`ok`, or why there is no mass), `z` (the redshift the fit assumes),
`m500_1e14`, `r500_kpc`, `m200_1e14`, `c200`, `Z_fit`, `pout_logergpcm3`, each median with `_lo` and `_hi` (16th and
84th percentile of the chain), `nh_1022`, `n_images`, `nfree`, `nwalkers`, `pixsize_as`, the background seeds and
fallbacks, the source masking, the centre (`mock_centre_flag`, `mock_centre_offset_arcmin`), run times, and the
conventions of the molecular weight. `reference_mass_1e14`, `published_m500_1e14` and `ratio_fit_over_pub` hold the
true M500c of the target list: simulation truth, never an input of a model.

The chains are not converged, and `m500_lo`, `m500_hi`, `m500_relerr` and the other `_lo`, `_hi` columns are too
narrow. They describe the short chain, not the uncertainty of the mass, and no error bar of a fit is to be quoted
from them. The diagnostics are in the columns `chain_*` (`chain_rhat`, `chain_ess_bulk_raw`, `chain_acceptance`,
...).

QC flags (`tngxmm.massfit.fit_qc.qc_flags`): `qc_prior_edge_c200`, `qc_prior_edge_Z` (the median within 2.5 per
cent of a prior bound), `qc_pout_runaway`, `qc_centre`, `qc_bg_fallback`, `qc_field_edge`, `qc_no_seed`, and
`qc_excluded` (any of them: the fits the pre-registered science sample leaves out). `chain_lp_rising` is reported
and is not a cut. On the 11,851 fits of 2026-12-04, `qc_excluded` is set for 6,562 (55 per cent), mostly by
`qc_prior_edge_Z` (3,891), `qc_bg_fallback` (2,625) and `qc_pout_runaway` (1,969). Whether these flags, written for
converged chains of pass 1, are the right training filter for the short chains of pass 2 is not decided.

Flags of the mocks from the truth: `core_point_detected`, `core_masked_render`, `core_masked_fit` (the core of the
cluster masked as a point source; `docs/dev/pass2_run/images/README.md`, "Views whose own core was masked as a point
source"). Diagnostics, never inputs.

Provenance: `code_git_hash`, `code_version`, `preset`, `preset_hash`, `fit_options_sha256`, `image_tree_sha256`,
`fitted_utc`, `seed`. The switches are one JSON string in `fitfix`.
