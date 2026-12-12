# Pass 2: fit-free pairs and augmented copies of the training views (release pairs-augment-pass2-2026-12-09)

Two inputs of the next map network and flow, each several hours of a 72-core node to make and both needing the
fit environment (mbproj2d, XSPEC) or the native band images, which exist only on the cluster. Published with
`tngxmm data publish releases/pairs-augment-pass2-2026-12-09.yml`; fetched with
`tngxmm data fetch <root> --item pass2_pairs_fitfree` or `--item pass2_augment`. `SHA256SUMS` lists every file.

## Fit-free pairs (`pairs_fitfree_*.h5`, 30 GB)

Made by `ml.build_fitfree_pairs`, `ml.build_obs_fitfree_pairs` (`tngxmm ml fitfree-pairs`, module `tngxmm.ml.fitfree`, which describes the format). Every
pass-2 mock view (29,490, in 128 files `pairs_fitfree_pNN_MM.h5`) and every fitted observation (802, in
`pairs_fitfree_obs_NN.h5`) on a frame of +-2 Mpc about the centre the fit used, 128 pixels (31 kpc each). Inputs:
counts and exposure of the four SAS bands, cameras summed. Targets of the mocks: the 13 simulation maps on the
same pixels. Auxiliary targets: four layers of the fit and its scalars, for a network that learns them beside the
maps without reading them. `pairs_fitfree_mock_index.csv` and `pairs_fitfree_obs_index.csv` hold the scalars of
every view and the file it is in.

The mock files carry the split of every view (21,330 train, 3,864 validation, 4,296 test). The test views are in
the files as rows, as in every pass-2 release; nothing in this release was trained or scored on them. The four
band images of observation 0672090101 (MOS1) have no exposure map and were left out of its frame.

## Augmented copies of the training views (`augment_*.h5`, 19 GB)

Made by `ml.augment_views` (`tngxmm ml augment`, module `tngxmm.ml.augment`), two copies of each of the 21,167
training views of the fitted-R500 pairs (`map_pairs128`), with the targets of the original pair:

| Files | Copy |
|---|---|
| `augment_thin_pNN.h5` | the view thinned photon by photon to the exposure of a shorter real observation (`f`, the ratio); fit layers and the four bands |
| `augment_mask_pNN.h5` | the fit layers rebuilt from the stored chain with the SAS sources masked only above a detection likelihood `det_ml` drawn between 10 and 100 (`dlogl`: change of the likelihood of the stored best sample) |

21,167 thinned copies and 21,166 masked ones. The masked copy of
`v1_flamingo_l1m8_pass2_extra-s078-h75731200-v5` is missing: the rebuild cannot reproduce that fit's background
seeds (it recorded none for some components), and the rebuild stops rather than write layers that differ from the
fit. Its thinned copy and its original pair are there.

The copies were made by jobs 1913893 (tree 336ae7c; stopped at its time limit with 734 copies not written) and
1914614 (tree 03044f0, the same tasks and seeds, those 734). `augment_tasks_rerun.csv` is the task table of the
second job (time and error of each copy); the first job wrote none.
