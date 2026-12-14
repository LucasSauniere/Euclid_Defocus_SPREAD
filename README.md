# Euclid Defocus

Python tools for analysing focus and optical aberrations in Euclid NISP commissioning images. The package connects astrometry, Gaia cross-matching, PSF extraction, detector master tables, external Zernike predictions, and aberration or encircled-energy validation.

## Install and test

```sh
uv sync --locked --no-default-groups --group dev
uv run --locked --no-default-groups --group dev euclid-defocus-pipeline --help
uv run --locked --no-default-groups --group dev pytest
```

The [batch command guide](docs/CLI.md) explains the input and output contracts and how to select focus, finefocus, or individual stages. See [the workflow overview](docs/README.md) for the analysis entry points and [the scripts guide](scripts/README.md) for standalone processing commands.

## What this snapshot includes

- `src/euclid_defocus/`: the analysis package, CLI, and packaged stage implementations.
- `configs/`: separate focus and finefocus analysis profiles.
- `scripts/pipeline/`: standalone batch entry points.
- `tests/`: synthetic and data-free checks, including preservation of observation order across PSF export and prediction combination.

Flight data, prediction models and weights, saved results, research notebooks, and institutional transfer helpers are not part of this snapshot. Real-data processing needs authorized inputs, a configured solver and index files where needed, and an external predictor for the prediction stage. The tests do not retrieve Gaia data or run inference on flight data.

This is a local review snapshot. Publication and licensing are separate decisions.
