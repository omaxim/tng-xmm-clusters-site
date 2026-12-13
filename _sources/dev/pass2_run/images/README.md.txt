# Images of pass 2 (release images-pass2-2026-12-03)

The merged 0.5-2 keV image of every mock view of pass 2: 29,490 views, six of each of 4,915 FLAMINGO L1_m8 halos,
each generated under the observing conditions of the XMM-Newton observation it is paired with. One file per piece of
the run (p00 to p15), one table for all views, and the function that normalises an image as the pipeline does.

## Files

| File | Content |
|---|---|
| `images_pass2_pNN.npz` (16) | per view of the piece: `image_id`, `counts` (int32, 648 x 648), and three masks as packed bits: `covered`, `source_mask_all`, `source_mask_fill` |
| `views_pass2.csv` | one row per view (60 columns, below) |
| `normalise.py` | `load_piece` and `normalise`, numpy and scipy only |

An image is the full frame the hydrostatic fit reads: 648 x 648 pixels of 4 arcsec, 43.2 arcmin across, the counts of
the three EPIC cameras summed, with background, chip gaps, vignetting and point sources as generated. Nothing is
cropped, recentred or resampled, and nothing is normalised: the normalisation is left to the reader.

- `covered`: the pixels with exposure (the coverage map of the view above the threshold of the photometry).
- `source_mask_all`: discs about every source of the SAS `edetect_chain` list of the image, with the mask radii of
  the luminosity photometry.
- `source_mask_fill`: the same without the sources inside the protected core (16.5 arcsec about the cluster centre,
  where SAS lists the cluster itself): the mask the normalisation fills.

## Normalisation

```python
import pandas as pd
from normalise import load_piece, normalise

views = pd.read_csv("views_pass2.csv", dtype={"image_id": str}).set_index("image_id")
ids, counts, covered, src_all, src_fill = load_piece("images_pass2_p00.npz")
r = views.loc[ids[0]]
img = normalise(counts[0], covered[0], src_fill[0], r.centre_x, r.centre_y, r.sky_counts_px, r.white_counts_px)
```

`img` is in [0, 1]. The steps (`tngxmm.bank.render_masked` of the repository, version `v40-masked-rim-log-1`):
masked sources filled with the mean of their ring about the cluster centre; a Gaussian of 1.5 pixels; the logarithm,
with 1 at the white level and 0 at the sky level, each image by itself.

- White level (`white_counts_px`): the 99th percentile pixel of the central 10 per cent (area) of the smoothed
  frame, the normalisation of Chadayammuri et al. (2024, MNRAS, arXiv:2410.22416, section 2.3).
- Sky level (`sky_counts_px`): the sector-clipped mean counts per pixel of the 20 per cent of covered pixels farthest
  from the centroid of the coverage, with every source masked. It replaces the floor of 4 orders of magnitude of
  that paper, whose images have no background. It uses neither a fit nor the cluster position.

`normalise` with the values of the table reproduces the pipeline's renders exactly (checked on 12 images against
the PNG renders: no difference in any pixel). All 29,490 frames have the flag `ok`.

## The table

Identity: `image_id` (the key of the image files), `name` (the name of the fit; its folder in the fits release is
`<name>_pass2`), `piece`, `snap`, `halo_id` (the row of the halo in the SOAP-HBT catalogue of the snapshot), `view`
(0 to 5).

The same halo has another `halo_id` at another snapshot. `halo_group` is the HBT+ track of the halo, the same at
every snapshot: 2,136 tracks for the 4,915 halo-snapshots. Any split or cross-validation fold has to keep a track
together; grouping by `halo_id` leaks. `split` is the frozen split by track (train 21,330 views, val 3,864, test
4,296; no track in two of them).

Observations, as ten-digit strings with their leading zeros: `paired_obsid` and `conditions_obsid` (the same
observation: the one whose exposure, background, pointing and redshift the view was generated with, and the one to
compare the view with), and `physics_donor_obsid` (the observation whose fitted mass and redshift the halo was
matched to; the same as `paired_obsid` for 99.1 per cent of the views). There are 665 different `paired_obsid`
and 657 different physics donors. The fit tables of the real observations store `obsid` as a number, without
the leading zeros: pad to ten digits before joining.

Other names of a view in other tables: the targets of the generation call it `view_id`
(`v4_flamingo_l1m8_pass2_extra-s<snap>-h<halo>-v<view>`, the key of the random streams), the pairing table has
`mock_name`, which is the name of the pass-1 fit of the halo (`..._v0`) for all six views. Join those tables on
(`snap`, `halo_id`, `view`).

Redshifts: `z_snap` (the snapshot), `z_obs` (the redshift the view was generated at, that of the paired
observation), `z_fit` (the redshift the hydrostatic fit assumes: `z_obs` plus `z_fit_offset`, drawn from the error
of the paired observation's redshift when that is photometric, `z_fit_type` = phot; 3,328 views).

Truth of the halo, from the simulation. The true mass a fitted mass is compared with is `m500c_zobs_msun`, with its
radius `r500c_zobs_kpc`: the mass inside the radius that encloses 500 times the critical density at `z_obs`, the
redshift the view is observed at (`docs/definitions.md`, M_true). `m500c_true_msun`, `r500c_true_kpc`,
`m200c_true_msun`, `r200c_true_kpc` are the SOAP catalogue values at the redshift of the snapshot (physical kpc);
they differ from the former because the critical density differs (log10 of `m500c_zobs_msun / m500c_true_msun`:
median -0.014, 5 to 95 per cent -0.061 to +0.044). `lx_intrinsic_r500_erg_s` is the rest-frame 0.5-2 keV
luminosity. Every other truth column, the hydrostatic masses of the simulation included, is in the release
`truth-pass2-fixed-2026-12-03`.

Observation: `exposure_eff_s`, `nh_1e22`, `pn_submode`.

Seed photometry of the fit target (not the fit): `m500_seed_msun`, `r500_seed_kpc`, `lx_r500_seed_erg_s`,
`lx_r500_seed_flag`, and the centre `centre_x`, `centre_y` (0-indexed pixels) that the normalisation uses.

Levels of the normalisation: `sky_counts_px`, `n_rim_px`, `white_counts_px`, `range_dex`, `n_sources`,
`masked_frac`, `covered_frac`, `flag`, `fill_ring_px`, `smooth_sigma_px`, `render_version`.

Geometry, to project a quantity of the simulation on the image (`docs/sim-maps.md` of the repository): the line of
sight `los_*` and the sky axes `sky_a_*`, `sky_b_*` in box coordinates (`projection` = icosahedral6), the roll
`posangle_deg`, the pixel of the halo centre `clust_x`, `clust_y`, and the pixel scale `kpc_per_pixel` =
`d_a_kpc` x 4 arcsec at `z_eff` = `z_obs` in the cosmology of the generation (`h0_km_s_mpc` = 68.1, `om0` = 0.306,
FLAMINGO's). For a particle at the offset dp (physical kpc of the snapshot) from the halo centre:

```text
xs, ys = dp . sky_a / kpc_per_pixel,  dp . sky_b / kpc_per_pixel
px = clust_x + xs cos P - ys sin P,   py = clust_y + xs sin P + ys cos P      (P = posangle_deg)
```

The halo centre is SOAP `InputHalos/HaloCentre`; it is not in the table and is read from the FLAMINGO catalogue by
`snap` and `halo_id`.

## To know

- The fits of these views are in the release `fits-pass2-2026-11-30` (in progress when this was made) and are joined
  through `name`; the full view folders (per-camera images, exposure maps, source lists) are in
  `views-pass2-2026-11-29`.
- One halo (snapshot 70, halo 76577550; M500c = 2.6e14 Msun) has an intrinsic luminosity of 4.6e45 erg/s and up to
  179,161 counts in a pixel, which is why the counts are int32. It is in the files as generated.
- The paired real observations are not in this release.
- The handedness of the projection formula (a mirror flip) was not tested on a lopsided halo; the placement and the
  roll were (the projected gas lies on the X-ray image to one pixel for three halos).

## How the files were made (2026-12-03)

From the view folders of the 16 pieces, with the code of commit 79c8b3b: `tngxmm bank levels` on the list of all
views with the centres of their fit targets (the level table, all flags ok), then `pack_piece.py` per piece.
The package rebuilds the view table and the two source tables exactly (`tngxmm bank view-catalogue`, `view-table`,
`source-tables`; nodes `bank.build_view_catalogue`, `bank.build_view_table`, `bank.collect_source_tables`).
The geometry columns are `tngxmm sim view-geometry` of commit deafe21. One file downloaded again from the release
had the sha256 of its source.

## Source lists

The masks above are discs drawn with this project's radii. To mask differently (another radius, a cut in
significance or flux, point sources only), two tables list the sources of every view, one row a source, keyed by
`image_id`:

| File | Rows | Content |
|---|---|---|
| `sources_detected_pass2.csv.gz` | 1.8 million, 3 to 163 a view (median 61) | the SAS `edetect_chain` list of the view: `ML_ID_SRC`, `RA`, `DEC`, `RADEC_ERR`, `X_IMA`, `Y_IMA`, `DET_ML` (10 and above), `EXT`, `EXT_ERR` (pixels; 0 = point-like), `FLUX`, `FLUX_ERR` (erg cm-2 s-1, the summary row of the SAS list over its five detection bands with SAS's count-rate-to-flux factors; use it to rank sources, the band of the number has not been checked here) |
| `sources_injected_pass2.csv.gz` | 173 a view | the point sources put into the mock, detected or not: `SRC_ID`, `X_IMA`, `Y_IMA`, `RA`, `DEC`, `FX`, `GAMMA`, `LOGNH`, `Z_SRC` |
| `build_source_tables.py` | | the script that collected both from the view folders |

`X_IMA`, `Y_IMA` are pixel coordinates of the 648 x 648 image in the FITS convention: the centre of the first pixel
is 1, so the array index is the value minus 1 (checked against the centres of 1,989 isolated mask discs: median
offset 1.00 pixel in both axes). `source_mask_all` covers the point-like detections; a detection with `EXT` > 0 (the
cluster itself, or another extended source) is in the table but not in the mask. `n_sources` of the view table
counts the point-like detections (`EXT` = 0), not the rows of the detected list. `masked_frac` is the masked
fraction of the frame the levels were measured on; it differs from the fraction of covered pixels under
`source_mask_all` by up to 0.006.

## Views whose own core was masked as a point source

In some views the core of the cluster is so compact that SAS lists it as a point-like source (`EXT` = 0). The masks
spare the sources within 16.5 arcsec of the centre the masking used; where that centre lay away from the core, the
core was masked like any point source, in the render and in the fit, and the fit centred elsewhere. Three columns,
computed from the true halo centre (`clust_x`, `clust_y`), so diagnostics of the mocks and never inputs:

* `core_point_detected`: a point-like SAS detection lies within 16 arcsec of the true halo centre (2,230 views);
* `core_masked_render`: of those, the detection lies more than 16.5 arcsec from `centre_x`, `centre_y`, so the
  render masked and filled it (761 views, 479 halos);
* `core_masked_fit`: the detection lies more than 16.5 arcsec from the centre the fit took, so the fit masked it
  (717 views, all among the 761).

For `core_masked_fit` the fitted mass over the true mass has a median of 0.775 (0.914 for the other views), and 72
per cent of these fits are excluded by the QC flags. There is no counterpart for the real observations, whose true
centre is unknown.
