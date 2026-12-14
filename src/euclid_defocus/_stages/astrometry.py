import os
import numpy as np
import matplotlib.pyplot as plt
from astropy import units as u
from astropy.io import fits
from astropop.logger import logger
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import multiprocessing

logger.setLevel("WARNING")

from euclid_defocus.general_tools import df_full_finefocus, df_full_focus, data_path

nx, ny = 2040, 2040

def process_single_image(args):
    """Process a single image - designed to work with multiprocessing"""
    lv1_path, type_focus, output_dir = args
    
    # Import inside function for multiprocessing compatibility
    from euclid_defocus.astrometry_tools import solve_astrometry_paral, check_astrometry_exists
    
    lv1_filename = os.path.basename(lv1_path)
    base_filename = os.path.splitext(lv1_filename)[0]
    wcs_filename = f"{base_filename}_wcs.fits"
    output_path = os.path.join(output_dir, wcs_filename)
    
    # Check if astrometry already exists
    if check_astrometry_exists(output_path):
        print(f"  → Skipping {lv1_filename} (already processed)")
        return {
            'success': True,
            'skipped': True,
            'lv1_path': lv1_path,
            'wcs_filename': wcs_filename,
            'output_path': output_path
        }
    
    try:
        print(f"  → Processing: {lv1_filename}")
        
        # Solve astrometry
        astrometric_solution = solve_astrometry_paral(
            lv1_path, 
            type_focus=type_focus,
            center_coord=(None, None),
            search_radius=1. if type_focus == "finefocus" else 5.
        )
        
        if astrometric_solution is None:
            print(f"  → Failed to solve astrometry for {lv1_filename}")
            return {
                'success': False,
                'lv1_path': lv1_path,
                'error': 'Astrometry solving failed'
            }
        
        # Create WCS header
        wcs = astrometric_solution.wcs
        header = wcs.to_header(relax=True)
        
        # Add metadata to header
        header['FILENAME'] = (lv1_filename, 'Original LV1 file')
        header['BASENAME'] = (base_filename, 'Base filename')
        header['FOCTYPE'] = (type_focus, 'Focus type')
        header['SEARCHRD'] = (1. if type_focus == "finefocus" else 5., 'Search radius (deg)')
        header['PROCDATE'] = (datetime.now().isoformat(), 'Process date/time')
        
        # Create HDU and save file
        hdu = fits.PrimaryHDU(header=header)
        hdu.writeto(output_path, overwrite=True)
        
        print(f"  → Saved WCS solution to: {wcs_filename}")
        
        return {
            'success': True,
            'skipped': False,
            'lv1_path': lv1_path,
            'wcs_filename': wcs_filename,
            'output_path': output_path,
            'astrometric_solution': astrometric_solution
        }
        
    except Exception as e:
        print(f"  → ERROR processing {lv1_filename}: {e}")
        return {
            'success': False,
            'lv1_path': lv1_path,
            'error': str(e)
        }

def main():
    type_focus = "focus"   
    # type_focus = "finefocus" 
    
    df = df_full_finefocus.copy() if type_focus == "finefocus" else df_full_focus.copy()
    
    # Create output directory
    output_dir = os.path.join(data_path, 'Astrometries', type_focus)
    os.makedirs(output_dir, exist_ok=True)
    
    all_lv1_paths = df['lv1_path'].unique()
    
    print(f"\nProcessing {len(all_lv1_paths)} {type_focus} images...\n")
    
    # Determine number of processes (use available CPU cores - 1, min 1)
    max_workers = max(1, multiprocessing.cpu_count() - 1)
    print(f"Using {max_workers} parallel processes\n")
    
    # Prepare arguments for parallel processing
    process_args = [(lv1_path, type_focus, output_dir) for lv1_path in all_lv1_paths]
    
    successful_results = []
    skipped_results = []
    failed_results = []
    
    # Process in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all jobs
        future_to_path = {
            executor.submit(process_single_image, args): args[0] 
            for args in process_args
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_path):
            lv1_path = future_to_path[future]
            try:
                result = future.result()
                if result['success']:
                    if result.get('skipped', False):
                        skipped_results.append(result)
                    else:
                        successful_results.append(result)
                else:
                    failed_results.append(result)
                    
            except Exception as e:
                print(f"Exception occurred for {lv1_path}: {e}")
                failed_results.append({
                    'success': False,
                    'lv1_path': lv1_path,
                    'error': str(e)
                })
    
    # Print summary
    print(f"\n" + "="*60)
    print(f"PROCESSING SUMMARY for {type_focus}:")
    print(f"  Total images: {len(all_lv1_paths)}")
    print(f"  Successfully processed: {len(successful_results)}")
    print(f"  Skipped (already existed): {len(skipped_results)}")
    print(f"  Failed: {len(failed_results)}")
    print(f"="*60)
    
    if failed_results:
        print(f"\nFailed images:")
        for result in failed_results:
            print(f"  - {os.path.basename(result['lv1_path'])}: {result.get('error', 'Unknown error')}")
    
    saved_files = [result['wcs_filename'] for result in successful_results]
    print(f"\nSaved {len(saved_files)} new WCS FITS files to: {output_dir}")
    
    return successful_results, skipped_results, failed_results

if __name__ == "__main__":
    main()