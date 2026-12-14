import os

import numpy as np
import matplotlib.pyplot as plt

from astropy import units as u

from astropy.io import fits

from astropop.logger import logger
logger.setLevel("WARNING")          # keep output tidy

from euclid_defocus.general_tools import df_full_finefocus,df_full_focus, data_path

nx,ny = 2040,2040

from euclid_defocus.astrometry_tools import solve_astrometry

type_focus = "focus"   
# type_focus = "finefocus" 

df = df_full_finefocus.copy() if type_focus == "finefocus" else df_full_focus.copy()

astrometric_solutions = []
saved_files = []

print(f"\nProcessing {type_focus} images...\n")

all_lv1_paths = df['lv1_path'].unique()

for index, lv1_path in enumerate(all_lv1_paths):

    print(f"\nProcessing image {index+1}/{len(all_lv1_paths)}: {lv1_path}")
    
    # Solve astrometry
    astrometric_solution = solve_astrometry(lv1_path, type_focus=type_focus, 
                                     center_coord=(None, None),
                                     search_radius=1. if type_focus == "finefocus" else 5.)
    
    lv1_filename = os.path.basename(lv1_path)
    base_filename = os.path.splitext(lv1_filename)[0]
    # Create output filename with WCS suffix
    wcs_filename = f"{base_filename}_wcs.fits"
    output_path = os.path.join(data_path, 'Astrometries', type_focus,wcs_filename)
    
    # Create WCS header
    wcs = astrometric_solution.wcs
    header = wcs.to_header(relax=True)
    
    # Add metadata to header
    header['FILENAME'] = (lv1_filename, 'Original LV1 file')
    header['BASENAME'] = (base_filename, 'Base filename')
    header['FOCTYPE'] = (type_focus, 'Focus type')
    header['SOLUTION'] = (index, 'Solution index')
    header['SEARCHRD'] = (1. if type_focus == "finefocus" else 5., 'Search radius (deg)')

    # Add processing timestamp
    from datetime import datetime
    header['PROCDATE'] = (datetime.now().isoformat(), 'Process date/time')
    
    # Create HDU and save individual file
    hdu = fits.PrimaryHDU(header=header)
    
    try:
        hdu.writeto(output_path, overwrite=True)
        print(f"  → Saved WCS solution to: {wcs_filename}")
        saved_files.append(wcs_filename)
        astrometric_solutions.append(astrometric_solution)
        
    except Exception as e:
        print(f"  → ERROR saving {wcs_filename}: {e}")
        continue
    
    # break  # Uncomment to test with just one file

print(f"\nProcessed {len(astrometric_solutions)} {type_focus} images.")
print(f"Saved {len(saved_files)} individual WCS FITS files to: {data_path}/")

# # Optional: Also create a summary file with all solutions
# create_summary = True  # Set to False if you don't want the summary file

# if create_summary and saved_files:
#     print(f"\nCreating summary file...")
    
#     # Create summary HDU list
#     hdul = fits.HDUList()
    
#     # Primary HDU with summary information
#     primary_header = fits.Header()
#     primary_header['COMMENT'] = f'Summary of {len(saved_files)} {type_focus} WCS solutions'
#     primary_header['NFILES'] = (len(saved_files), 'Number of processed files')
#     primary_header['TYPEFOCUS'] = (type_focus, 'Focus type')
#     primary_header['PROCDATE'] = (datetime.now().isoformat(), 'Processing date and time')
    
#     primary_hdu = fits.PrimaryHDU(header=primary_header)
#     hdul.append(primary_hdu)
    
#     # Add each WCS solution as an extension
#     for i, (astro_sol, lv1_filename, wcs_filename) in enumerate(zip(astrometric_solutions, 
#                                                                    df['lv1_filename'].unique()[:len(astrometric_solutions)], 
#                                                                    saved_files)):
#         wcs = astro_sol.wcs
#         header = wcs.to_header(relax=True)
        
#         # Add metadata
#         header['FILENAME'] = (lv1_filename, 'Original LV1 filename')
#         header['WCSFILE'] = (wcs_filename, 'Individual WCS FITS filename')
#         header['EXTNAME'] = (f'WCS_{i:03d}', 'Extension name')
        
#         # Create extension HDU
#         ext_hdu = fits.ImageHDU(header=header, name=f'WCS_{i:03d}')
#         hdul.append(ext_hdu)
    
#     # Save summary file
#     summary_filename = f"summary_{type_focus}_wcs_solutions.fits"
#     summary_path = os.path.join(data_path, summary_filename)
    
#     try:
#         hdul.writeto(summary_path, overwrite=True)
#         print(f"Saved summary file: {summary_filename}")
#     except Exception as e:
#         print(f"ERROR saving summary file: {e}")

# # Print file listing
# print(f"\nIndividual WCS files created:")
# for i, (original, wcs_file) in enumerate(zip(df['lv1_filename'].unique()[:len(saved_files)], saved_files)):
#     print(f"  {i+1:2d}. {os.path.basename(original)} → {wcs_file}")

# print(f"\nAll files saved to: {code_path}data/")