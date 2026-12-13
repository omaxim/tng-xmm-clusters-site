# Pass 2: results of the estimator, the map network and the flow (release ml-results-pass2-2026-12-09)

What took hours of CPU or GPU after the fits: the luminosity of every fit, the estimator arms, the population
weights, the five map networks, the four flow runs, the deprojected masses and the out-of-domain scores. With this
release and the fits, layers and pairs of the earlier pass-2 releases, every figure of the map network and of the
luminosity can be remade without the cluster. Published with `tngxmm data publish releases/ml-results-pass2-2026-12-09.yml`;
fetched with `tngxmm data fetch <root> --item pass2_ml_results` (or a single item, see `src/tngxmm/core/fetch.yml`).
`SHA256SUMS` lists every file.

The test split (4,265 mock views) is in the tables as rows, but no score in this release was computed on its targets.

| File | Made by | Content |
|---|---|---|
| `fit_lx_pass2.csv` | `photometry.measure_fit_lx` (`tngxmm photometry fit-lx`) | 29,490 mock fits and 802 observation fits: LX inside the fitted R500 and core excised (0.15-1 fitted R500), rest-frame 0.5-2 keV [erg/s], with flags, the seed LX, M500 and R500 of the fit |
| `mock_lx_cex_pass2.csv`, `obs_lx_cex_pass2.csv` | `photometry.lx_cex_by_image` | the core-excised LX keyed by `image_id` |
| `mock_table_pass2.csv`, `obs_table_pass2.csv` | `ml.build_mock_table`, `ml.build_obs_table` | the inputs and target of the estimator, 29,490 mock views and 802 observations |
| `population.tar` | `ml.match_population` | weights of the mock views under k = 10, 30, 100 nearest mocks per observation, the matched quantities of the observations, the balance |
| `estimator_arms.tar` | `ml.fit_anchors`, `ml.fit_posterior` | every arm of the estimator: trees, MDN, out-of-fold anchors, posteriors of the mocks and the observations |
| `mapnet_A_no_bands.tar` ... `mapnet_E_bands_all.tar` | `ml.train_map_net`, `ml.predict_obs_maps` | the five U-Nets of 2026-12-08 (`docs/dev/MAP_NET.md`): `model.pt`, settings, history, validation scores, maps of the validation views and of the observations |
| `map_flows.tar` | `ml.train_map_flow`, `ml.map_flow_m500_obs` | flow runs `D_k128` (run 1), `D_k128_aug` (run 2, the one of the figures), `D_k128_ergoml`, `D_k128_ergoml_geometric`: `flow.pt`, history, M500 posteriors of validation views and observations with their sampled maps |
| `map_m500_tables.tar` | `ml.map_m500_val`, `ml.map_m500_obs`, `ml.compare_literature` | M500 of the network maps (fit profile and CCCP deprojection) for validation views and observations, and the comparisons with the catalogue masses |
| `maps_val_D.h5` | `ml.map_m500_val` | the maps of network D on the validation views, the input of the scale-transfer figure |
| `cylinders.tar` | `tngxmm ml cylinders` | cylinder masses of the simulation maps and the geometric factor |
| `ood.tar` | `embed.embed_frames`, `ml.ood_scores` | the frame embeddings (DINOv3 ViT-S/16, 8 orientations) of the training, validation and observed frames, and the out-of-domain scores |
| `lensing_maps.tar` | public products, unchanged | the convergence maps of the lensing clusters: SaWLens (Merten et al.), CATS v4.1 (Lenstool), BUFFALO; Hubble Frontier Fields models from MAST |
| `views_pass2.csv` | `tngxmm bank levels` | the view table of the 29,490 mock views (the same file as in `images-pass2-2026-12-03`), for the name, pairing and cosmology of each view |
| `lensing_clusters.yml` | | the five clusters, their fit folders and models, as `params:ml.lensing` reads them |

Paths inside the tables and the YAML are those of the machine the results were made on; `path_map` of the nodes, or
`tngxmm data fetch`, re-points them.
