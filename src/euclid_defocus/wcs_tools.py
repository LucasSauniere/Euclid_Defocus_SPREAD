
from astropy.io import fits
from astropy.wcs import WCS
import os
from . import code_path, data_path


def get_wcs_from_file(lv1_filename, type_focus):
    """
    Get WCS from a saved FITS file based on the LV1 filename
    
    Parameters:
    -----------
    lv1_filename : str
        Original LV1 filename (can be full path or just filename)
    wcs_directory : str, optional
        Directory where WCS FITS files are stored. 
        If None, uses data_path
    
    Returns:
    --------
    wcs : astropy.wcs.WCS or None
        WCS object if found, None if file doesn't exist or error occurs
    """
    
    # Set default directory if not provided
    wcs_directory = os.path.join(data_path,'Astrometries',type_focus)
    
    # Extract base filename without path and extension
    base_filename = os.path.splitext(os.path.basename(lv1_filename))[0]
    
    # Construct expected WCS filename
    wcs_filename = f"{base_filename}_wcs.fits"
    wcs_filepath = os.path.join(wcs_directory, wcs_filename)
    
    try:
        # Check if file exists
        if not os.path.exists(wcs_filepath):
            print(f"WCS file not found: {wcs_filepath}")
            return None
        
        # Open FITS file and extract WCS
        with fits.open(wcs_filepath) as hdul:
            # Get header from primary HDU
            header = hdul[0].header
            
            # Create WCS object from header
            wcs = WCS(header)
            
            # Verify WCS is valid
            if not wcs.has_celestial:
                print(f"Warning: WCS in {wcs_filename} does not have celestial coordinates")
                return None
            
            # print(f"Successfully loaded WCS from: {wcs_filename}")
            return wcs
            
    except Exception as e:
        print(f"Error loading WCS from {wcs_filepath}: {e}")
        return None

