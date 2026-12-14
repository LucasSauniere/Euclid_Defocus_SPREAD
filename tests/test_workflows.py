"""Consumer-level checks for saved-table alignment and JSON filter semantics."""

import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from euclid_defocus.image_tools import MasterTableBuilder
from euclid_defocus.workflows import load_config


def test_saved_prediction_rows_survive_filtering_and_external_data_root(tmp_path):
    # Persist the same HDF5/metadata/NPZ formats the real notebook workflow reads.
    tables = tmp_path / "Euclid_Master_tables" / "focus"
    predictions = tmp_path / "Spread_predictions" / "focus"
    indices = tmp_path / "Dataframes"
    for directory in (tables, predictions, indices):
        directory.mkdir(parents=True)
    index = pd.DataFrame({"test_id": [1, 2, 3], "defocus": [-10, 0, 10]})
    for campaign in ("focus", "finefocus"):
        index.to_pickle(indices / f"{campaign}_full.pkl")
    original = pd.DataFrame({
        "source_id": [7, 2, 7, 9, 2, 9, 2, 7, 9],
        "test_id": [3, 1, 2, 1, 2, 3, 3, 1, 2],
        "phot_rp_mean_mag": [15.5, 14.5, 15.5, 16.0, 15.0, 15.5, 15.5, 15.5, 15.5],
        "flag_saturation": [True, False, False, False, False, False, False, False, False],
        "flag_multiple_sources": [False, False, False, False, False, True, False, False, False],
    })
    original.to_hdf(tables / "master_table_detector_11_ext.h5", key="master_table")
    with (tables / "master_table_detector_11_ext_metadata.pkl").open("wb") as stream:
        pickle.dump({"per_obs_row_map": {}, "filenames": [], "observation_index_info": {}}, stream)
    coefficients = np.zeros((len(original), 9))
    coefficients[:, 8] = 0.1 + 0.01 * np.arange(len(original))
    np.savez(predictions / "predicted_zernike_coeffs_nidspos_11_focus.npz",
             predicted_coeffs=coefficients)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "type_focus": "focus", "detector_ids": ["11"], "aberration_type": "trefoil_o",
        "dict_conditions": {"phot_rp_mean_mag": [15.0, 16.0]},
    }), encoding="utf-8")
    # Fresh process reads environment configuration before import and has no cached data.
    scenario = """
import sys
import numpy as np
from euclid_defocus.workflows import load_config, load_detector_tables, run_aberration_analysis
config = load_config(sys.argv[1])
saved = load_detector_tables(config)["11"]
assert saved["test_id"].tolist() == [3, 1, 2, 1, 2, 3, 3, 1, 2]
analyzer = run_aberration_analysis(config)
selected = analyzer.detector_results["11"]["master_table_filtered"]
assert selected["source_id"].tolist() == [7, 9, 2, 2, 7, 9]
np.testing.assert_allclose(selected["aberration_pred_norm"], [0.12, 0.13, 0.14, 0.16, 0.17, 0.18])
"""
    subprocess.run(
        [sys.executable, "-c", scenario, str(profile)], check=True,
        env={**os.environ, "EUCLID_DEFOCUS_DATA": str(tmp_path), "MPLBACKEND": "Agg"},
        capture_output=True, text=True,
    )


def test_json_conditions_apply_open_bounds_and_non_null_selection(tmp_path):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps({
        "dict_conditions": {"mag": [None, 16], "teff_gspphot": "notna"},
    }), encoding="utf-8")
    config = load_config(path)
    table = pd.DataFrame({
        "source_id": [1, 2, 3, 4],
        "mag": [14.0, 16.0, 16.5, 15.5],
        "teff_gspphot": [5000, 6000, 7000, np.nan],
    })
    selected = MasterTableBuilder.filter_conditions(table, config.dict_conditions)
    assert selected["source_id"].tolist() == [1, 2]


def test_unknown_profile_field_is_not_silently_ignored(tmp_path):
    path = tmp_path / "analysis.json"
    path.write_text('{"type_foucs": "finefocus"}', encoding="utf-8")
    with pytest.raises(TypeError, match="type_foucs"):
        load_config(path)
