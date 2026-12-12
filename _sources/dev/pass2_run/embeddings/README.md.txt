# Pass 2: image embeddings of every view

Release `embeddings-pass2-2026-12-06`. Embeddings of the two images of each of the 29,490 pass-2 views that the
network is to see (`docs/dev/DECISIONS.md`, "Images given to the network"): the image itself and the residual of its
hydrostatic fit.

| File | Content |
|---|---|
| `emb_plain.npz` | the image: the masked render of the release `images-pass2-2026-12-03` (`tngxmm.bank.render_masked`, the normalisation of `docs/dev/RULES.md`), 640 x 640 |
| `emb_residual.npz` | the residual: `sig` of the release `fitlayers-pass2-2026-12-06`, resampled to 640 x 640 over 3 fitted R500 either side of the fit centre, clipped at -5 and +5 sigma, grey (`residual_png.py`) |
| `residual_png.py`, `embed_all.py` | the scripts |

Being added (not all in the release yet), made by the pipeline command `tngxmm embed views` (node
`embed.embed_views`; the same model and preprocessing, and it reproduces the two files above bit for bit):

| File | Views | Image |
|---|---|---|
| `emb_plain_unmasked.npz` | the 29,490 mock views | the full frame without any source mask (`tngxmm bank render-masked` on levels measured with `--masking none`) |
| `emb_obs_masked.npz` | the fitted real observations | the full frame with the SAS sources masked, as `emb_plain.npz` for the mocks |
| `emb_obs_unmasked.npz` | the same | the full frame without the mask |
| `emb_obs_residual.npz` | the same | the residual of the fit, as `emb_residual.npz` for the mocks |
| `obs_ids.csv` | | the observations of the three files, in their row order (`image_id` = the ten-digit obsid) |

The three image types are made by the same code for mocks and observations: `tngxmm.bank.render_masked` for the
frames and `tngxmm.massfit.fit_layers` for the residual. One fitted observation is missing: its mosaic is not on the
4 arcsec grid of the others and is never resampled (flag `off_grid`).

Each file holds `image_id` (the rows in the order of `views_pass2.csv`), `cls` (float32, 29,490 x 384: the class
token, the pooler output of the model) and `patch_mean` (float32, 29,490 x 384: the mean of the patch tokens), and
the strings `model` and `revision`.

Model: DINOv3 ViT-S/16 (`facebook/dinov3-vits16-pretrain-lvd1689m`, revision
`114c1379950215c8b35dfcd4e90a5c251dde0d32`), on CPU, with the preprocessing of `tngxmm.embed.extract_dinov3`: the
640 x 640 PNG as it is, scaled to [0, 1], ImageNet mean and standard deviation, no resize. The same model and
preprocessing gave the test behind the decision (1,500 fits; `DECISIONS.md`).

Caveats. The residual frame is scaled to the fitted R500 and keeps the fit's pixel size, so its embedding carries the
fitted angular size of the cluster; a model that also gets the redshift and the fitted mass has that information
anyway. In 761 views the core of the cluster was masked as a point source (`core_masked_render` of the view table);
their images show a filled disc where the core is.
