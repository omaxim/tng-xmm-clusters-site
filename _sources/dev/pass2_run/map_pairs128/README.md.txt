# Pass 2: image-to-map pairs, 128 pixels, by split (release map-pairs128-pass2-2026-12-09)

Every pass-2 fit on one frame: 2 fitted R500 either side of the fit centre, 128 x 128 pixels, with the per-band
inputs and all 13 simulation maps as targets. The pairs were made by `tngxmm ml map-pairs --npix 128` with
`--fit-dirs` (bands) and `tngxmm ml map-add-targets` (the six further maps), and cut into the files of this release
by `tngxmm ml pack-pairs` (`docs/dev/MAP_NET.md`). The commit of the packing is in the release notes.

| File | Content |
|---|---|
| `map_pairs128_train_NN.h5` (16) | the 21,167 training views, 1,400 to a file |
| `map_pairs128_val_NN.h5` (3) | the 3,844 validation views |
| `map_pairs128_test_NN.h5` (4) | the 4,265 test views. Nothing in the project has read their targets; keep it that way until the final test |
| `map_pairs128_obs.h5` | the 798 fitted observations with an R500: inputs, bands and baselines, no targets |
| `parts.csv` | every file with its split, views, bytes and sha256 |

Splits are by halo track (every view and snapshot of one halo is in one split). 214 mock fits have no fitted R500
and no frame and are in no file.

## A pair file

| Dataset | Shape | Content |
|---|---|---|
| `inputs` | (views, 6, 128, 128) | counts in 0.5-2 keV, model counts, the smooth cluster of the model, exposure [s], fraction of the pixel the fit used, residual significance |
| `bands` | (views, 8, 128, 128) | counts of the four SAS bands 0.5-1, 1-2, 2-4.5, 4.5-12 keV, then the exposure of each [s], cameras summed |
| `baselines` | (views, 2, 128, 128) | the NFW halo of the fit [Msun kpc-2], circular and with the axis ratio of the X-ray image |
| `targets` | (views, 13, 128, 128) | the maps named in `attrs['targets']`, in this order: `total_mass`, `dm`, `gas`, `stars` [Msun kpc-2], `compton_y` [none], `xray_sb` [erg s-1 pc-2, intrinsic 0.5-2 keV], `t_sl` [keV], `metallicity` [solar], `agn_recent` [Msun kpc-2], `sigma_los`, `sigma_los_slice`, `v_los`, `v_los_slice` [km s-1]; NaN where the frame leaves the simulated cube |
| scalars | (views,) | `image_id`, `split`, `halo_group`, `z_fit`, `m_hse_msun`, `r500_fit_kpc`, `r500_fit_arcsec`, `c200`, `m_total_msun`, `r500c_true_kpc`, `qc_excluded`, ... |

Row = y, column = x of the image; no flip. The units and the projection depth of the maps are those of
`docs/sim-maps.md` (whole cube, half side 4 true R500c; the `_slice` maps 200 kpc).

## Reading it

```
gh release download map-pairs128-pass2-2026-12-09 -R omaxim/tng-xmm-clusters -D pairs128
python -c "from tngxmm.ml.mapnet import load_pairs; d = load_pairs('pairs128', splits=('train', 'val'), targets=('total_mass', 'dm'))"
```

`load_pairs` reads every file of the folder; `splits` keeps the views of those splits and leaves the file of the
observations to `splits=None`. Each file is complete in itself: no folder of further targets is needed.
