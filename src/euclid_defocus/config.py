"""Workspace and external-data paths, shared by scripts and notebooks.

Environment overrides are read once when the package is imported.
"""
import os
from pathlib import Path
from shutil import which


def _workspace_root():
    override = os.environ.get("EUCLID_DEFOCUS_ROOT")
    if override:
        return str(Path(override).expanduser().resolve())
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return str(parent)
    return str(Path.cwd())


def _path(variable, default, legacy=None):
    value = os.environ.get(variable) or (os.environ.get(legacy) if legacy else None) or default
    return str(Path(value).expanduser().resolve())


code_path = _workspace_root()
data_path = _path("EUCLID_DEFOCUS_DATA", Path(code_path) / "data", "EUCLID_DEFOCUS_DATA_PATH")
dbbuilder_root_path = _path(
    "EUCLID_DEFOCUS_FLIGHT_ROOT", Path.home() / "Desktop" / "Thesis" / "Data_Flight",
    "EUCLID_DEFOCUS_EXTERNAL_ROOT",
)
dbbuilder_path = _path(
    "EUCLID_DEFOCUS_LV1",
    Path(dbbuilder_root_path) / "dbbuilder_raw_data" / "FLIGHT" / "LV1",
)
catalog_path = _path("EUCLID_DEFOCUS_CATALOGS", Path(dbbuilder_root_path) / "CATALOGS", "EUCLID_DEFOCUS_CATALOG_PATH")
solve_field_path = os.environ.get("EUCLID_DEFOCUS_SOLVE_FIELD") or which("solve-field") or "solve-field"


def _astrometry_config():
    override = os.environ.get("EUCLID_DEFOCUS_ASTROMETRY_CONFIG")
    if override:
        return str(Path(override).expanduser().resolve())
    solver = Path(solve_field_path).resolve()
    for candidate in (solver.parent.parent / "etc" / "astrometry.cfg", Path("/etc/astrometry.cfg")):
        if candidate.is_file():
            return str(candidate)
    return None


config_file_path = _astrometry_config()
latex_path = _path("EUCLID_DEFOCUS_LATEX", "/Library/TeX/texbin", "EUCLID_DEFOCUS_LATEX_PATH")