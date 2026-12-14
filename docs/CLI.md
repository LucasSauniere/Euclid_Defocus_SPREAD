# Command-line pipeline

The batch command prepares observed stellar PSFs from Euclid NISP commissioning data for an external SPREAD predictor, then reconnects the returned aberration estimates to the original observations. It uses the same processing stages as the standalone scripts and supports the `focus` and `finefocus` profiles. Flight data and SPREAD’s model weights are not bundled.

```sh
uv sync --locked --no-default-groups --group dev
uv run --locked --no-default-groups --group dev euclid-defocus-pipeline --help
```

For a real run, prepare a dedicated work directory containing `file_listing/full/Focus_listing.csv` and/or `Finefocus_listing.csv`. Point `--external-root` at the authorized flight-data mount or its `dbbuilder_raw_data/FLIGHT/LV1` directory. Point `--data-root` at the dedicated work directory, not an original working dataset.

```sh
uv run --locked --no-default-groups --group dev euclid-defocus-pipeline \
  --external-root /path/to/flight-data \
  --data-root /path/to/run \
  --focus-types focus \
  --stages export combine
```

Export and combine require the existing trusted master tables; combine also uses existing predictions. These paths preserve the original master-table row order. Predictions are checked for row count, finite values, and matching IDs when those IDs are present. For verified alignment across a separate predictor, include `source_id`, `test_id` and `obs_id` in its output.

Stages are `astrometry`, `gaia`, `master`, `export`, `predict` and `combine`. Astrometry needs the solver and index files; Gaia needs authorized network access; prediction needs a separately supplied trusted command. No model or flight data is included. The predictor receives the campaign and input/output locations via `EUCLID_DEFOCUS_FOCUS`, `EUCLID_DEFOCUS_PSF_DIR` and `EUCLID_DEFOCUS_PREDICTIONS_DIR`. The command accepts shell-style quoting for arguments, not shell evaluation. Only open trusted metadata and PSF archives: existing master-table and crop formats can contain serialized Python objects.

The newer environment variable names are preferred. The existing `EUCLID_DEFOCUS_DATA_PATH`, `EUCLID_DEFOCUS_EXTERNAL_ROOT`, `EUCLID_DEFOCUS_CATALOG_PATH` and `EUCLID_DEFOCUS_LATEX_PATH` aliases remain accepted.


The repository snapshot does not contain flight data, model weights, notebook outputs, or the institution-specific transfer tools. Keep these in a separate authorized workspace.
