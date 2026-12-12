# Pass 2: data, model and residual of every fit

Release `fitlayers-pass2-2026-12-06`. For each of the 29,490 pass-2 fits, the image the fit was made on, the
best-fit model on the same pixels and the residual between them. They are the inputs of the decision of 2026-12-03
that the network sees each view together with the residual of its fit (`docs/dev/DECISIONS.md`, "Images given to the
network").

| File | Content |
|---|---|
| `fit_layers_<piece>.tar` | `<piece>/<image_id>.npz`, one per view of the piece |
| `fit_layers_pass2.csv` | one row per view: `image_id`, `piece`, grid size `ny`, `nx`, centre `oy`, `ox`, `pix_as`, `r500_px`, `dlogl`, `n_fit_px` (pixels the fit used), `data_counts`, `model_counts` (summed over those pixels) |
| `make_fit_layers.py` | the script that made them |

## One file

| Array | Content |
|---|---|
| `data` | float32 (ny, nx): counts of the soft-band image the fit used, 0.5-2 keV, MOS1 + MOS2 + pn summed, on the fit's grid; nothing masked |
| `model` | float32: the model at the best stored sample of the chain on the same pixels: cluster, backgrounds and the exposure of each camera |
| `exposed` | bool: the pixels the fit used (exposed, inside the crop, not under a masked source) |
| `sig` | float32: (data - model) over its Poisson error after smoothing both with a Gaussian of 2 fit pixels (`tngxmm.massfit.render_fit_v4.significance`); NaN where no pixel was used |
| `oy`, `ox` | the centre of the model on the grid (pixel indices, row and column) |
| `pix_as` | the size of a fit pixel [arcsec]: 8 for 72 per cent of the views, up to 28 for the most extended |
| `r500_px` | the fitted R500 in fit pixels |
| `dlogl` | the log-likelihood of the rebuilt model at the best stored sample minus the one the chain recorded; a rebuild was refused above 1 in absolute value (largest here 0.08) |

The grid is the fit's own: the crop of 3 fitted R500 about the fit centre, binned to `pix_as`, so it differs from
view to view (64 to 320 pixels on a side) and is not the 648 x 648 grid of the image release. Row 0 is south (FITS
order). To place it on the image of the same view, the centre and the pixel size are enough: the fit grid is the
4 arcsec image binned by `pix_as / 4` about the fit centre.

## How they were made

Each fit was rebuilt from its stored result with `tngxmm.massfit.render_fit_v4.rebuild_fit` of the fitter's own
commit (`6c792b9`): the same images, responses, source mask and parameters; the rebuild checks the image names and
the digest of the image tree against the fit's provenance. Fits made on the second cluster (pieces p07 to p14 in
part) record that cluster's paths; they were rebuilt from the identical copies of their images and source lists,
and passed the same checks.

## Format 2 (being made)

The files of this release are format 1 (the arrays above), which the package cannot write again. The package now writes format 2
(`tngxmm massfit fit-layers`, node `analysis.fit_layers`, `tngxmm.massfit.fit_layers`), which adds `cluster` (the
cluster alone, convolved with the PSF, without background and exposure map), `surface` (the same with the flat
backgrounds) and `exposure` (the summed exposure maps [s]), and the scalars `kpc_per_arcsec`, `z`, `m500_1e14`
and `r500_kpc`. Format 2 for all mocks is being made and is not in this release yet; the layers of the 802 real
observations, format 2, are in `observations-pass2-2026-12-07`. The figure `viz.plot_fit3d` needs format 2.

The residual images that were embedded (release `embeddings-pass2-2026-12-06`) are `sig` resampled to 640 x 640
over 3 fitted R500 either side of the centre, clipped at -5 and +5 and scaled to grey (`residual_png.py`).
