import numpy as np 
from astropy.io import fits
import tempfile
from astropop.astrometry import AstrometrySolver
from .general_tools import get_path, get_data, dbbuilder_path

from .config import catalog_path,solve_field_path,config_file_path
from . import estimated_position_fov

import os 

from astropop.logger import logger
logger.setLevel("WARNING") 


class _ConfiguredAstrometrySolver(AstrometrySolver):
    """Add native backend configuration to the pinned Astropop option parser."""

    def __init__(self, command, backend_config):
        super().__init__(solve_field=command)
        self.backend_config = backend_config

    def _parse_options(self, options):
        return ["--backend-config", self.backend_config, *super()._parse_options(options)]


def _create_solver(temp_dir):
    # Astropop 0.9.4 no longer accepts config_file/config constructor arguments.
    # Keep the existing native settings, extra catalog path and parallel indexing.
    backend_config = os.path.join(temp_dir, "astrometry.cfg")
    with open(backend_config, "w", encoding="utf-8") as output:
        if config_file_path is not None:
            with open(config_file_path, encoding="utf-8") as source:
                output.write(source.read())
        output.write(f"\nadd_path {catalog_path}\ninparallel\nautoindex\n")
    return _ConfiguredAstrometrySolver(solve_field_path, backend_config)


def solve_astrometry(path_lv1_filename,type_focus="focus",center_coord=(None, None),search_radius=1.0):
    # Create a temporary FITS file with the cropped image
    temp_dir = tempfile.mkdtemp()
    temp_filename = os.path.join(temp_dir, 'temp_solve.fits')

    # Create a new HDU with the cropped image
    img = get_data(path_lv1_filename)

    hdul = fits.open(path_lv1_filename)
    header = hdul[1].header.copy()
    img = get_data(path_lv1_filename)
    ny, nx = img.shape
    header['NAXIS1'] = nx
    header['NAXIS2'] = ny

    # Create new HDU with cropped image
    temp_hdul = fits.PrimaryHDU(data=img, header=header)
    temp_hdul.writeto(temp_filename, overwrite=True)

    solver = _create_solver(temp_dir)

    center_ra, center_dec = center_coord
    # If center coordinates are not provided, use default values
    if center_ra is None or center_dec is None:
        center_ra,center_dec = estimated_position_fov(type_focus)
        print(f"No center coordinates provided, using default values : RA={center_ra}, Dec={center_dec}")
    else : 
        print(f"Using provided center coordinates: RA={center_ra}, Dec={center_dec}")

    try:
        if hasattr(search_radius, 'value'):
            search_radius_value = search_radius.value
        else : 
            search_radius_value = search_radius

        # Solve astrometry
        wcs_solution = solver.solve_field(
            filename=temp_filename,
            # Remove the sources parameter - it's not supported this way
            options={
                'ra': center_ra,
                'dec': center_dec,
                'radius': search_radius_value,
                'scale-low': 0.28,     # arcsec/pixel lower bound
                'scale-high': 0.32,   # arcsec/pixel upper bound
                'scale-units': 'arcsecperpix',
                'downsample': '4',  # Downsample for faster solving
            }
        )
        print("Astrometric solution successful!\n")

    except Exception as e:
        wcs_solution = None
        print(f"Error during astrometric solving: {e}")

    return wcs_solution


def check_astrometry_exists(output_path):
    """
    Check if astrometry solution already exists and is valid.
    
    Args:
        output_path (str): Path to the potential WCS FITS file
        
    Returns:
        bool: True if valid astrometry exists, False otherwise
    """
    if not os.path.exists(output_path):
        return False
    
    try:
        # Try to open and validate the FITS file
        with fits.open(output_path) as hdul:
            header = hdul[0].header
            
            # Check if it has essential WCS keywords
            required_keywords = ['CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2']
            if all(keyword in header for keyword in required_keywords):
                # Additional check: ensure PROCDATE exists (our custom keyword)
                if 'PROCDATE' in header:
                    return True
        
        return False
        
    except Exception as e:
        print(f"Warning: Error reading existing WCS file {output_path}: {e}")
        return False

def solve_astrometry_paral(path_lv1_filename, type_focus="focus", center_coord=(None, None), search_radius=1.0):
    """
    Solve astrometry for a given LV1 file.
    
    Args:
        path_lv1_filename (str): Path to the LV1 FITS file
        type_focus (str): Type of focus ('focus' or 'finefocus')
        center_coord (tuple): (RA, Dec) center coordinates in degrees
        search_radius (float): Search radius in degrees
        
    Returns:
        AstrometrySolution or None: Astrometry solution object or None if failed
    """
    # Create a temporary FITS file with the cropped image
    temp_dir = tempfile.mkdtemp()
    temp_filename = os.path.join(temp_dir, 'temp_solve.fits')
    
    try:
        # Create a new HDU with the cropped image
        img = get_data(path_lv1_filename)

        hdul = fits.open(path_lv1_filename)
        header = hdul[1].header.copy()
        hdul.close()
        
        ny, nx = img.shape
        header['NAXIS1'] = nx
        header['NAXIS2'] = ny

        # Create new HDU with cropped image
        temp_hdul = fits.PrimaryHDU(data=img, header=header)
        temp_hdul.writeto(temp_filename, overwrite=True)

        solver = _create_solver(temp_dir)

        center_ra, center_dec = center_coord
        # If center coordinates are not provided, use default values
        if center_ra is None or center_dec is None:
            center_ra, center_dec = estimated_position_fov(type_focus)
            print(f"No center coordinates provided, using default values: RA={center_ra}, Dec={center_dec}")
        else: 
            print(f"Using provided center coordinates: RA={center_ra}, Dec={center_dec}")

        try:
            search_radius = float(search_radius)
            # Solve astrometry
            wcs_solution = solver.solve_field(
                filename=temp_filename,
                options={
                    'ra': center_ra,
                    'dec': center_dec,
                    'radius': search_radius,
                    'scale-low': 0.28,     # arcsec/pixel lower bound
                    'scale-high': 0.32,   # arcsec/pixel upper bound
                    'scale-units': 'arcsecperpix',
                    'downsample': '4',  # Downsample for faster solving
                    'cpulimit': 120,       # Native solver CPU limit in seconds
                    'overwrite': None,
                    'no-plots': None,
                }
            )
            
            if wcs_solution is not None:
                print("Astrometric solution successful!")
            else:
                print("Astrometric solution failed!")

        except Exception as e:
            wcs_solution = None
            print(f"Error during astrometric solving: {e}")

        return wcs_solution
        
    except Exception as e:
        print(f"Error in solve_astrometry: {e}")
        return None
        
    finally:
        # Clean up temporary files
        try:
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
            os.rmdir(temp_dir)
        except Exception as e:
            print(f"Warning: Could not clean up temporary files: {e}")