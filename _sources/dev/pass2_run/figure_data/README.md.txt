# Pass 2: the data of the figures (release figure-data-pass2-2026-12-09)

Every figure of the map network, the flow and the luminosity, stored as exactly what it draws: the gallery maps and
sampled masses, the posterior tables of the calibration, the spectra of the scale transfer, the luminosity tables.
One `.npz` per figure (`tngxmm.viz.figure_data`; nothing is pickled), an `index.csv` per family. About 8 MB.

| Folder | Written by | Figures |
|---|---|---|
| `figure_data/map_flow` | `viz.map_flow_data` | `gallery_val`, `gallery_obs`, `calibration` (with its table) |
| `figure_data/map_m500` | `viz.map_m500_data` | `m500_test`, `cylinder_vs_total`, `scale_transfer`, `scores_by_fit_state` (a table) |
| `figure_data/lx_mass` | `viz.lx_mass_data` | `fig_mass_lx_core_excised`, `scaling_in_domain`, `scaling_matched` |

To redraw them on any machine:

```bash
tngxmm data fetch ~/tngxmm-figures --item pass2_figure_data
source ~/tngxmm-figures/activate.sh            # sets TNGXMM_FIGURE_DATA
kedro run --pipeline viz --nodes viz.plot_map_flow,viz.plot_map_m500,viz.plot_lx_mass
```

or, without Kedro, `tngxmm viz map-flow --data $TNGXMM_FIGURE_DATA/map_flow --out figs/map_flow` (and `map-m500`,
`lx-mass` alike). Drawing needs matplotlib only: no pairs, network, flow or GPU.

The data were made by `make.sh` (in the archive) with the tree of the commit in the release notes, from the inputs
of `ml-results-pass2-2026-12-09` and the earlier pass-2 releases. Drawn from them on a machine without the cluster
(`kedro run --env release`), the figures are pixel-identical to those of the documentation (`docs/figures.md`). The
three luminosity figures carry the nine mock fits that finished after the luminosity study of 2026-12-01 (28,821
mock fits instead of 28,812; every number of the scaling figures unchanged). Pixel identity holds with the matplotlib the figures were drawn with (3.7.0, the
`embed` environment); another version draws the same content with small differences in the text.
