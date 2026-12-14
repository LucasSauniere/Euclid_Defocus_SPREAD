"""Data-free numerical and filtering regressions from legacy process demos."""

import numpy as np
import pandas as pd

from euclid_defocus.fitting_tools import AberrationFitter
from euclid_defocus.image_tools import MasterTableBuilder


def test_absolute_fit_model_has_shifted_vertex():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        AberrationFitter._abs_value_func((1.0, 2.0, 0.5), x),
        [2.5, 1.5, 0.5, 1.5, 2.5],
    )
    np.testing.assert_allclose(
        AberrationFitter._abs_value_func((2.0, 0.0, 1.0), x),
        [1.0, 3.0, 5.0, 7.0, 9.0],
    )


def test_master_table_filters_concurrent_bounds_and_missing_values():
    table = pd.DataFrame(
        {
            "source_id": [1, 2, 3, 4, 5, 6],
            "magnitude": [14.5, 15.2, 15.8, 16.2, 15.6, 15.4],
            "temperature": [4800, 5200, 5800, 6200, np.nan, 5100],
            "parallax": [0.5, 1.2, 5.0, 8.5, 12.0, np.nan],
        }
    )
    selected = MasterTableBuilder.filter_conditions(
        table,
        {"magnitude": (15.0, 16.0), "temperature": (5000, None), "parallax": "notna"},
    )
    assert selected["source_id"].tolist() == [2, 3]
    assert table["source_id"].tolist() == [1, 2, 3, 4, 5, 6]


def test_master_table_filter_notna_and_upper_bound():
    table = pd.DataFrame({"source_id": [1, 2, 3, 4], "distance": [np.nan, 2.0, 5.0, 6.0]})
    selected = MasterTableBuilder.filter_conditions(table, {"distance": ("notna", 5.0)})
    assert selected["source_id"].tolist() == [2, 3]
