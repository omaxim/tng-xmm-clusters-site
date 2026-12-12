# Scripts of the pass-2 run (30 November 2026)

The scripts the pass-2 views, uploads and fits were run with on Vera and Viper, as they were at the time. They
hold the paths of those machines and are kept as a record and as a starting point; `../PASS2_CONTINUE.md` says
what each product is and where it went.

* `pairing/`: the pairing call, the check of every paired observation against the two rules the generation
  applies, and the observations left out.
* `views/views_vera.sh`: one piece of views and source detection on a Vera node.
* `fits/fits48.sh`: 48 h fit job, pieces in chunks, uploads its own fits; `jobids48` lists the jobs submitted.
  `prepare_piece.sh` (with `fetch_full.sh`) brings a piece from Viper to Vera in the layout the fitter needs.
  `fetch_images_par.sh`, `fetch_rest.sh` and `localise.py` were the two-step way used for p00 to p04;
  `submit_piece.sh` is the 16 h job p15 started with; `check_first.py` compared the first fits with pass 1.
* `upload/`: view archives and finished fits to GitHub releases from Vera; `upload_viper/`: the same for views
  from the Viper login node.
