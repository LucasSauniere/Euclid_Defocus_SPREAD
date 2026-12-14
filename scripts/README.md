# Standalone pipeline scripts

Install the package first, then run from the project root. For a single command that joins stages together, use [the CLI](../docs/CLI.md).

| Stage | Standalone entry points |
| --- | --- |
| Astrometry | `01_process_all_astrometries_serial.py`, `01_process_all_astrometries_parallel.py`, `01_process_astrometries_finefocus.py` |
| Gaia sources | `02_recover_gaia_sources_serial.py`, `02_recover_gaia_sources_parallel.py` |
| Detector master tables | `03_extract_gaia_sources_serial.py`, `03_extract_gaia_sources_optimized.py` |
| PSF export | `04_save_psfs.py` |

Files are in `scripts/pipeline/`. Use one variant per stage. For example:

```sh
uv run --locked --no-default-groups --group dev python scripts/pipeline/03_extract_gaia_sources_optimized.py --help
```

The real-data tools require project-specific data paths and, for the relevant stages, astrometry indices or authorized Gaia network access. Institutional transfer scripts, historical data-dependent demos, and the alternative dataset-specific export helper remain local and are intentionally excluded from this snapshot.
