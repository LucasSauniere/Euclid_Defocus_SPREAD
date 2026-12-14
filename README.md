# Euclid Defocus: SPREAD on real NISP data

This repository is the real-data application of SPREAD. It prepares observed stellar point spread functions (PSFs) from Euclid NISP commissioning focus exposures, sends the PSF crops to an external SPREAD predictor, and analyses the returned optical aberrations as Zernike coefficients. The aim is to see how the inference behaves on flight observations, not just on simulated PSFs.

The workflow covers astrometric calibration, Gaia cross-matching, PSF extraction and filtering, and analysis of focus and encircled energy across detectors. SPREAD's training code and model weights are separate; this repo supplies the path from flight images to model inputs and from predictions back to the observations.

## How the projects fit together

| Project | Role |
| --- | --- |
| **PSFCraft** | Generates simulations and synthetic PSFs. |
| **PSFZerNet (ZerNet)** | First machine-learning prototype for inferring optical aberrations from PSFs. |
| **SPREAD** | Extends the inference to noisy PSF images using diffusion models and CNNs. |
| **Euclid Defocus** | Applies SPREAD to observed Euclid NISP PSFs and analyses the predictions on real focus data. |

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

Flight data, prediction models and weights, saved results, research notebooks, and institutional transfer helpers are not part of this snapshot. Real-data processing requires authorized inputs, a configured solver and index files where needed, and an external predictor for the prediction stage. The tests do not retrieve Gaia data or run inference on flight data.

This is a local review snapshot. Publication and licensing are separate decisions.
