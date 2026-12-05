# Pass 2: maps of the simulated halos on the grid of the mock images

Thirteen maps for each of the 29,490 pass-2 views, made from the FLAMINGO L1_m8 particles of the halo and projected
along the line of sight of the view onto the pixels of its mock image: 648 x 648 pixels of 4 arcsec, with the
placement on the detector and the roll of the view. A map overlays the image of the same `image_id` in the release
`images-pass2-2026-12-03` pixel for pixel. No instrument, background or noise is in a map.

One release per map, 16 files each (one per piece of the view list, `maps_<map>_pNN.h5`):

| Map | Unit | Content | Release | GB |
|---|---|---|---|---|
| `total_mass` | solMass kpc-2 | surface density of all matter (dark matter + gas + stars) | `maps-pass2-total-mass-2026-12-04` | 10.4 |
| `dm` | solMass kpc-2 | surface density of the dark matter | `maps-pass2-dm-2026-12-04` | 5.8 |
| `gas` | solMass kpc-2 | surface density of the gas | `maps-pass2-gas-2026-12-04` | 7.3 |
| `stars` | solMass kpc-2 | surface density of the stars | `maps-pass2-stars-2026-12-04` | 1.5 |
| `compton_y` | dimensionless | Compton y of the thermal Sunyaev-Zeldovich effect | `maps-pass2-compton-y-2026-12-04` | 6.9 |
| `xray_sb` | erg s-1 pc-2 | intrinsic X-ray surface brightness, rest-frame 0.5-2 keV, no instrument | `maps-pass2-xray-sb-2026-12-04` | 6.6 |
| `t_sl` | keV | spectroscopic-like temperature of the hot gas above 0.1 keV | `maps-pass2-t-sl-2026-12-04` | 8.2 |
| `v_los` | km s-1 | line-of-sight velocity of the hot gas, weighted by its X-ray luminosity, bulk velocity of the halo removed; positive = receding | `maps-pass2-v-los-2026-12-04` | 10.2 |
| `sigma_los` | km s-1 | line-of-sight velocity dispersion with the same weights | `maps-pass2-sigma-los-2026-12-04` | 8.7 |
| `metallicity` | solar (Z = 0.0134) | mass-weighted metallicity of the hot gas | `maps-pass2-metallicity-2026-12-04` | 10.0 |
| `agn_recent` | solMass kpc-2 | surface density of the gas heated by AGN feedback in the last Gyr | `maps-pass2-agn-recent-2026-12-04` | 1.4 |
| `v_los_slice` | km s-1 | mass-weighted line-of-sight velocity of the hot gas (above 10^5.5 K) in a slice 200 kpc thick about the halo centre | `maps-pass2-v-los-slice-2026-12-04` | 10.4 |
| `sigma_los_slice` | km s-1 | velocity dispersion in the same slice | `maps-pass2-sigma-los-slice-2026-12-04` | 9.6 |

The first eleven are sums or weighted means through the whole cube of particles read for the halo, 4 R500c on each
side of its centre. The last two are a thin slice, as in Saha et al. (2026). The gas is spread over the pixels with
its SPH kernel; dark matter and stars fall into the pixel that contains them. Definitions, weights and sources:
the documentation page "Simulation maps" (`docs/sim-maps.md`) and the ledger entries `sim.map_smoothing` and
`sim.map_depth`. Code: `tngxmm sim store-maps` at commit `f42b205`.

## A file

HDF5, one per map and piece:

| Dataset | Content |
|---|---|
| `image_id` | the views of the piece, sorted; the key of `views_pass2.csv` and of the image files |
| `data` | float16, (views, 648, 648), row = y, column = x as in the image arrays; one view per chunk, gzip |
| `peak` | float64, the largest value of each view in the unit of the map |
| `done` | true for every view |

Root attributes: `map`, `unit`, `encoding`, `format` (`tngxmm-map-store-1`), `smoothing`, `half_side_r500`,
`los_depth_r500` (-1: the whole cube), `agn_window_gyr`, `slice_thickness_kpc`, `slice_hot_min_k`.

Encoding. The two velocity maps (`v_los`, `v_los_slice`) hold the value itself. Every other map holds
log10(value / peak): the value is `peak * 10 ** data`, a stored `-inf` is zero. NaN is a pixel without a value: a
weighted mean where there is no weight (outside the cube, or no hot gas on the sightline).

```python
import h5py, numpy as np

with h5py.File("maps_dm_p03.h5") as f:
    ids = f["image_id"].asstr()[:]
    i = int(np.flatnonzero(ids == "v1_flamingo_l1m8_pass2_extra-s058-h10451392-v1")[0])
    stored = f["data"][i].astype(float)
    dm = stored if f.attrs["encoding"] == "value" else f["peak"][i] * 10.0 ** stored    # Msun / kpc^2
```

or, with the package, `tngxmm.sim.halo_maps.load_store_maps(root, piece, image_id)` on a folder
`<root>/<map>/maps_<map>_pNN.h5`.

## Joining

`image_id` joins a map to its image, to the view table (truth, geometry, track, split) and to the fit table. The
piece of a view is the column `piece` of the view table. The physical scale of a pixel is `kpc_per_pixel` of the
view table (at the redshift of the snapshot, in the cosmology of the simulation); the centre of the halo is at
(`clust_x`, `clust_y`).

## What to know

* The maps are at the snapshot of the halo, the mock at `z_obs`; the pixel grid is that of the mock.
* Float16 keeps about three significant digits of the logarithm (a relative step of 0.1 per cent near the peak,
  coarser far below it) and of a velocity.
* The handedness of the projection was checked against the mock images on 60 views (the coded mapping fits best in
  50); it has not been tested on a single strongly lopsided halo.
* The halo's bulk velocity is the physical one (the correction of 2026-12-03).
