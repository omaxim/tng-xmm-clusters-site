# The fitted observations in the layout of the mocks (release observations-pass2-2026-12-07)

The 802 XMM-Newton observations that were fitted with the code, switches and short chains of pass 2, packaged as
the mock views are: the merged image as an array with its masks, one table of the observations, the table of the
fits with the QC flags, the data, model and residual of every fit, and the three rendered images whose embeddings
are in `embeddings-pass2-2026-12-06`. Every file was made with the command that made its counterpart for the mocks.

## Files

| File | Content | Counterpart for the mocks |
|---|---|---|
| `images_obs.npz` | 801 frames: `image_id`, `counts` (int32, 648 x 648), and `covered`, `source_mask_all`, `source_mask_fill` as packed bits | `images_pass2_pNN.npz` of `images-pass2-2026-12-03` |
| `observations_pass2.csv` | one row per observation (below) | `views_pass2.csv` |
| `results_obs.csv` | one row per fit, with the QC flags | `results_pass2.csv` of `fits-pass2-2026-11-30` |
| `fit_layers_obs.tar`, `fit_layers_obs.csv` | `obs/<image_id>.npz`, one per fit, and their index | `fit_layers_pNN.tar` of `fitlayers-pass2-2026-12-06` |
| `png640_masked_obs.tar`, `png640_unmasked_obs.tar`, `png640_residual_obs.tar` | `obs/<image_id>.png`, 640 x 640: the frame with the SAS sources masked, the frame as it is, the residual of the fit | in no release; the embeddings of all three are |
| `normalise.py` | `load_piece` and `normalise`, the file of the image release of the mocks | the same file |
| `build_obs_table.py` | the join that made `observations_pass2.csv`; the package rebuilds it byte for byte (`tngxmm bank obs-table`, node `bank.build_obs_release_table`) | |

`image_id` is the observation number as a string of ten digits, leading zeros kept, in every file. Read the tables
with `dtype={"image_id": str}`.

## Images

A frame is the merged 0.5-2 keV image of the three EPIC cameras on the grid the fit reads: 648 x 648 pixels of
4 arcsec, nothing cropped, recentred or normalised. `covered` is the summed band-2 exposure above the threshold of
the photometry; the two source masks are the discs of the SAS `edetect_chain` list with the radii of the luminosity
photometry, with and without the sources inside the protected core of 16.5 arcsec. The arrays were written by
`tngxmm bank pack-frames` (`tngxmm.bank.pack_frames`, commit 9f5f234) from the level table of `tngxmm bank levels`.

```python
import numpy as np, pandas as pd
from normalise import load_piece, normalise

obs = pd.read_csv("observations_pass2.csv", dtype={"image_id": str}).set_index("image_id")
ids, counts, covered, src_all, src_fill = load_piece("images_obs.npz")
r = obs.loc[ids[0]]
masked = normalise(counts[0], covered[0], src_fill[0], r.centre_x, r.centre_y, r.sky_counts_px, r.white_counts_px)
plain = normalise(counts[0], covered[0], np.zeros_like(src_fill[0]), r.centre_x, r.centre_y,
                  r.sky_counts_px_unmasked, r.white_counts_px_unmasked)
```

Both reproduce the renders of the pipeline: for 12 observations drawn at random, the colour-mapped result has no
pixel that differs from the 648 x 648 PNG of `tngxmm bank render-masked`, with the mask and without it.

One fitted observation, 0747420131, has no frame: its mosaic is not on the 4 arcsec grid, and the render never
resamples (flag `off_grid`). It has a fit, layers and a residual image, and no masked or unmasked image, so 801
of the 802 observations have all three embeddings.

## The table of the observations

Identity: `image_id`, `name` (the cluster), `cluster_id`, `sample`, `catalogue`.

Sky and redshift: `ra`, `dec` (the centre the fit took, degrees), `centre_rule` and `centre_flag` (how the centre
was chosen and whether it was flagged), `z`, `z_type` (spec, phot or untyped: 184, 98 and 520), `z_err` (given for every photometric redshift and for
165 of the spectroscopic ones).

Observation: `exposure_eff_s`, `nh_1e22`, `pn_submode` (empty for the 40 observations that are not in the table of
observing conditions, because they lend no conditions to a mock).

Seed photometry of the fit target (not the fit): `m500_seed_msun`, `r500_seed_kpc`, `lx_r500_seed_erg_s`,
`lx_r500_seed_flag`, `mass_seed_source`, and the centre `centre_x`, `centre_y` (0-indexed pixels) that the
normalisation uses.

Levels of the normalisation, measured as for the mocks: `sky_counts_px`, `n_rim_px`, `white_counts_px`,
`range_dex`, `n_sources`, `masked_frac`, `covered_frac`, `flag`, `render_version` with the SAS sources masked, and
`sky_counts_px_unmasked`, `white_counts_px_unmasked`, `range_dex_unmasked`, `flag_unmasked`,
`render_version_unmasked` on the frame as it is. The ring of the fill is 2 pixels and the smoothing 1.5 pixels, as
for the mocks.

Link to the mocks: `n_views_paired` is the number of pass-2 views generated under the conditions of the
observation (`paired_obsid` of `views_pass2.csv`; 665 observations have at least one), `n_views_physics_donor` the
number whose halo was matched to the fitted mass and redshift of the observation. `in_images` says whether the
frame is in `images_obs.npz`, `max_counts` is its brightest pixel.

There is no truth column: the mass of a real cluster is not known. Published masses are in `results_obs.csv`
(`reference_mass_1e14`, `reference_quantity`, `reference_source`, `published_m500_1e14`), as a check and never as
an input.

## The fits

`results_obs.csv` is the output of `tngxmm massfit fit-table` (node `analysis.fit_table`) on the 802 fit folders:
the scalars of every `result.json`, the chain diagnostics, the QC flags of `tngxmm.massfit.fit_qc` and the
provenance of the fit. The table of the mocks has the same columns, plus those of a view (piece, snapshot, halo,
view, the drawn redshift, the true centre and the three core flags) and without `cluster_id` and
`reference_legacy_hse_1e14`.

Of the 802 fits, 798 have the status `ok` and 4 are `unconstrained (no R500 crossing)`. 500 carry a QC flag that
excludes them (`qc_excluded`), 62 per cent against 55 per cent of the mocks:

| Flag | Fits |
|---|---|
| `qc_bg_fallback` | 229 |
| `qc_pout_runaway` | 220 |
| `qc_prior_edge_Z` | 205 |
| `qc_field_edge` | 21 |
| `qc_prior_edge_c200` | 14 |
| `qc_centre` | 5 |
| `qc_no_seed` | 0 |

A fit can carry several. 770 fits used 12 images, 14 used 8 and 18 another number (4 to 48); a pn exposure in a window mode is left out of a fit, because the background model needs the unexposed
corners of the detector, so three fits (0502790101, 0506210101, 0810231001) are MOS only.

The fit folders themselves (chains, mass profiles) are in the release `results-pass1-2026-11-29`
(`pass1_fits_obs_*.tar`).

## Data, model and residual

`fit_layers_obs.tar` holds one file per fit in format 2 of `tngxmm massfit fit-layers` (node
`analysis.fit_layers`): `data`, `model`, `exposed`, `sig`, `cluster` (the cluster alone, convolved with the PSF),
`surface` (with the flat backgrounds), `exposure`, and the scalars of the grid and of the fit
(`docs/dev/pass2_run/layers/README.md` of the repository). Every fit was rebuilt from its stored result; the
log-likelihood of the rebuilt model differs from the recorded one by at most 0.03. `fit_layers_obs.csv` is the
index: grid, centre, pixel size, fitted R500 in pixels and kpc, fitted mass, redshift, `dlogl`, and the counts of
data and model on the fitted pixels.

The residual PNG is `sig` over 3 fitted R500 either side of the fit centre, resampled to 640 x 640, clipped at -5
and +5 (`tngxmm massfit residual-images`). The R500 is the fitted one.

## To know

- No observation was refitted for this release, and no number of a fit was changed.
- The observations are fitted at their catalogue redshift; the mocks at the redshift of their paired observation
  plus a drawn offset where that redshift is photometric.
- The masks follow the SAS list of the observation, the mocks' follow the SAS list of the mock: the same tool, run
  on each side.
- Six of the 808 observations of the bank have no fit and are not here.
