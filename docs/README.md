# Euclid Defocus workflow

- [Command-line pipeline](CLI.md): configure a dedicated workspace, run selected stages, and verify prediction row order.
- [Batch scripts](../scripts/README.md): standalone entry points for the processing stages.
- [Focus analysis profile](../configs/focus.json) and [finefocus analysis profile](../configs/finefocus.json): separate parameter sets for the two campaigns.

The Python package also exposes the existing workflow helpers `load_config`, `load_detector_tables`, `run_aberration_analysis`, and `run_ee50_analysis` in `euclid_defocus.workflows`. They consume existing prepared tables and prediction products. Attach predictions to the original master-table rows before filtering. The synthetic tests cover alignment and filtering, not mission calibration.
