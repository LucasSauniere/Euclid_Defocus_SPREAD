"""
Euclid Defocus Analysis Package

Tools for analyzing telescope focus data using astrometric solutions.
"""

__version__ = "0.1.0"
__author__ = "Lucas Sauniere"

import os

# Import config first (it's just path definitions, no heavy imports)
from .config import dbbuilder_path, catalog_path,code_path,data_path,latex_path

from .det_tools import pixel_to_mosa_dataframe, nids_to_scs

# Lazy imports - these will be loaded on first access
# This prevents slow imports when you just want to import euclid_defocus
def __getattr__(name):
    """Lazy import heavy modules only when accessed"""
    if name in ['df_finefocus', 'df_focus', 'df_full_finefocus', 'df_full_focus', 'dfs', 'get_path', 'extract_star_crop', 'clear_dataframe_cache']:
        from .general_tools import df_finefocus, df_focus, df_full_finefocus, df_full_focus, get_path, dfs, extract_star_crop, clear_dataframe_cache
        globals().update({
            'df_finefocus': df_finefocus,
            'df_focus': df_focus,
            'df_full_finefocus': df_full_finefocus,
            'df_full_focus': df_full_focus,
            'dfs': dfs,
            'get_path': get_path,
            'extract_star_crop': extract_star_crop,
            'clear_dataframe_cache': clear_dataframe_cache
        })
        return globals()[name]
    elif name == 'EuclidGaiaQuery':
        from .query_tools import EuclidGaiaQuery
        globals()['EuclidGaiaQuery'] = EuclidGaiaQuery
        return EuclidGaiaQuery
    elif name == 'MasterTableBuilder':
        from .image_tools import MasterTableBuilder
        globals()['MasterTableBuilder'] = MasterTableBuilder
        return MasterTableBuilder
    elif name == 'DetectorAberrationAnalyzer':
        from .predictions_tools import DetectorAberrationAnalyzer
        globals()['DetectorAberrationAnalyzer'] = DetectorAberrationAnalyzer
        return DetectorAberrationAnalyzer
    elif name in ['PSFCentroidEstimator', 'EE50Calculator', 'DetectorEE50Analyzer']:
        from .ee_tools import PSFCentroidEstimator, EE50Calculator, DetectorEE50Analyzer
        globals().update({
            'PSFCentroidEstimator': PSFCentroidEstimator,
            'EE50Calculator': EE50Calculator,
            'DetectorEE50Analyzer': DetectorEE50Analyzer
        })
        return globals()[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


import warnings
from astropy.utils.exceptions import AstropyWarning
warnings.filterwarnings('ignore', message='.*has more axes.*than the image.*', category=AstropyWarning)

os.environ['ASTROMETRY_DATA_DIR'] = catalog_path
os.environ['PATH'] += ':/opt/homebrew/bin' # Add astrometry-net binaries to PATH
# Add TeX binaries to PATH for matplotlib rendering
# os.environ["PATH"] += ":/Library/TeX/texbin:"
os.environ["PATH"] += f":{latex_path}"

size_detectors = (2040, 2040)  # Size of the detectors in pixels

from astropy import units as u
estimated_position_fov = lambda type_focus: (89.5* u.deg,-67.5 * u.deg) if type_focus == "finefocus" else (83.5* u.deg, -67.5 * u.deg)

# from .plotting_tools import set_matplotlib_params
# set_matplotlib_params(use_tex=False,fontsize_offset=4)

import matplotlib
def set_rcparams(offset_fontsize=0):
    matplotlib.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 10 + offset_fontsize,
        "axes.titlesize": 12 + offset_fontsize,
        "axes.labelsize": 12 + offset_fontsize,
        "xtick.labelsize": 12 + offset_fontsize,
        "ytick.labelsize": 12 + offset_fontsize,
        "legend.fontsize": 12 + offset_fontsize,
        "figure.titlesize": 14 + offset_fontsize,
    })

# Optional: apply defaults immediately when the package is imported
set_rcparams(offset_fontsize=8)

__all__ = [
    'df_finefocus', 'df_focus', 'get_path', 'dbbuilder_path',
    'get_wcs_from_file', 'get_data'
]