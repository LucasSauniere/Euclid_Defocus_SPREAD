"""
det_tools.py

Minimal detector geometry tools for NISP → MOSA coordinate conversion.

This module provides a lightweight replacement for the WCS logic found in
DetectorData.cpp (GACEN), keeping only the pixel-to-reference conversion.

Author: (you)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Detector layout in MOSA reference frame
# Units are assumed to be mm (or consistent linear units)
# ----------------------------------------------------------------------

WCS = {
    "SCS11": {"START": [-78.0048, -82.2328], "STOP": [-41.3028, -82.2957], "coef": 0.999199986},
    "SCS12": {"START": [-38.2217, -82.2556], "STOP": [ -1.5197, -82.3122], "coef": 0.999199986},
    "SCS13": {"START": [  1.5163, -82.2458], "STOP": [ 38.2182, -82.3267], "coef": 0.999199986},
    "SCS14": {"START": [ 41.2661, -82.3063], "STOP": [ 77.9681, -82.3187], "coef": 0.999199986},

    "SCS21": {"START": [-77.9980, -39.2663], "STOP": [-41.2961, -39.3294], "coef": 0.999199986},
    "SCS22": {"START": [-38.2574, -39.3043], "STOP": [ -1.5554, -39.3570], "coef": 0.999199986},
    "SCS23": {"START": [  1.5226, -39.3893], "STOP": [ 38.2246, -39.4177], "coef": 0.999199986},
    "SCS24": {"START": [ 41.2920, -39.3418], "STOP": [ 77.9940, -39.3858], "coef": 0.999199986},

    "SCS31": {"START": [-41.2860,  39.3276], "STOP": [-77.9880,  39.3661], "coef": 0.999199986},
    "SCS32": {"START": [ -1.5087,  39.3198], "STOP": [-38.2106,  39.3794], "coef": 0.999199986},
    "SCS33": {"START": [ 38.1932,  39.2971], "STOP": [  1.4912,  39.3191], "coef": 0.999199986},
    "SCS34": {"START": [ 77.9797,  39.3158], "STOP": [ 41.2777,  39.3822], "coef": 0.999199986},

    "SCS41": {"START": [-41.2782,  82.2863], "STOP": [-77.9802,  82.3069], "coef": 0.999199986},
    "SCS42": {"START": [ -1.5109,  82.2878], "STOP": [-38.2129,  82.3539], "coef": 0.999199986},
    "SCS43": {"START": [ 38.2816,  82.2751], "STOP": [  1.5797,  82.3414], "coef": 0.999199986},
    "SCS44": {"START": [ 77.9919,  82.2545], "STOP": [ 41.2899,  82.2718], "coef": 0.999199986},
}


# ----------------------------------------------------------------------
# Core conversion function
# ----------------------------------------------------------------------

def pixel_to_mosa(
    scs: str,
    x_pix: float,
    y_pix: float,
    *,
    nx: int = 2048,
    ny: int = 2048,
    crpix_x: float = 4.0,
    crpix_y: float = 4.0,
) -> tuple[float, float]:
    """
    Convert NISP detector pixel coordinates to MOSA reference coordinates.

    This is a Python translation of the WCS pixel_to_wcs logic found in
    DetectorData.cpp, specialized for NISP → R_MOSA conversion.

    Parameters
    ----------
    scs : str
        Detector identifier (e.g. "SCS11", "SCS23", ...)
    x_pix, y_pix : float
        Pixel coordinates on the detector
    nx, ny : int, optional
        Detector size in pixels (default: 2048 x 2048)
    crpix_x, crpix_y : float, optional
        Reference pixel position (default: (4, 4))

    Returns
    -------
    (x_mosa, y_mosa) : tuple of float
        Coordinates in MOSA reference frame
    """

    if scs not in WCS:
        raise ValueError(f"Unknown detector '{scs}'")

    w = WCS[scs]

    start = np.asarray(w["START"], dtype=float)
    stop  = np.asarray(w["STOP"],  dtype=float)

    # Detector X axis direction in MOSA frame
    det_vec = stop - start

    # Detect inverted X axis (happens for SCS >= 33 in OT frame)
    invert = det_vec[0] < 0

    pixel_vec = det_vec / (nx - 1) * w["coef"]

    perp = np.array([-det_vec[1], det_vec[0]])
    perp /= np.linalg.norm(perp)

    if invert:
        perp *= -1

    # Pixel offsets from reference pixel
    dx = x_pix - crpix_x
    dy = y_pix - crpix_y

    # Final MOSA coordinates
    mosa = start + dx * pixel_vec + dy * pixel_vec[0] * perp

    return float(mosa[0]), float(mosa[1])

def nids_to_scs(nids_pos: int) -> str:
    """
    Convert NISP detector position number (e.g. 11, 23, 44)
    to SCS string (e.g. 'SCS11').
    """
    return f"SCS{int(nids_pos):02d}"

def pixel_to_mosa_array(
    scs: str,
    x_pix,
    y_pix,
    *,
    nx: int = 2048,
    crpix_x: float = 4.0,
    crpix_y: float = 4.0,
):
    """
    Vectorized NISP pixel → MOSA conversion.

    Parameters
    ----------
    scs : str
        Detector ID (e.g. "SCS23")
    x_pix, y_pix : array-like
        Pixel coordinates (NumPy array or pandas Series)
    nx : int
        Detector width
    crpix_x, crpix_y : float
        Reference pixel

    Returns
    -------
    x_mosa, y_mosa : np.ndarray
    """

    w = WCS[scs]

    start = np.asarray(w["START"], dtype=float)
    stop  = np.asarray(w["STOP"],  dtype=float)

    det_vec = stop - start

    # Detect inverted X axis (happens for SCS >= 33 in OT frame)
    invert = det_vec[0] < 0

    pixel_vec = det_vec / (nx - 1) * w["coef"]

    perp = np.array([-det_vec[1], det_vec[0]])
    perp /= np.linalg.norm(perp)

    if invert:
        perp *= -1

    x_pix = np.asarray(x_pix, dtype=float)
    y_pix = np.asarray(y_pix, dtype=float)

    dx = x_pix - crpix_x
    dy = y_pix - crpix_y

    x_mosa = start[0] + dx * pixel_vec[0] + dy * pixel_vec[0] * perp[0]
    y_mosa = start[1] + dx * pixel_vec[1] + dy * pixel_vec[0] * perp[1]

    return x_mosa, y_mosa

def pixel_to_mosa_dataframe(
    df: pd.DataFrame,
    *,
    x_col: str = "x",
    y_col: str = "y",
    det_col: str = "nids_pos",
) -> pd.DataFrame:
    """
    Convert detector pixel coordinates to MOSA coordinates
    for a DataFrame containing multiple NISP detectors.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain pixel coordinates and detector ID
    x_col, y_col : str
        Pixel coordinate column names
    det_col : str
        Detector number column (e.g. 11, 12, 44)

    Returns
    -------
    df : pandas.DataFrame
        Adds columns X_MOSA, Y_MOSA
    """

    df = df.copy()

    # Pre-allocate output columns
    df["X_MOSA"] = np.nan
    df["Y_MOSA"] = np.nan

    # Convert numeric detector → SCS key
    scs_series = df[det_col].map(nids_to_scs)

    # Group by detector and vectorize
    for scs, idx in scs_series.groupby(scs_series).groups.items():
        x_m, y_m = pixel_to_mosa_array(
            scs,
            df.loc[idx, x_col].values,
            df.loc[idx, y_col].values,
        )
        df.loc[idx, "X_MOSA"] = x_m
        df.loc[idx, "Y_MOSA"] = y_m

    return df


__all__ = [
    "WCS",
    "pixel_to_mosa",
    "nids_to_scs",
    "pixel_to_mosa_dataframe",
    "pixel_to_mosa_array",
]