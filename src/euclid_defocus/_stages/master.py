"""
Optimized Gaia Source Extraction Script

This script extracts Gaia sources for all detectors using parallel processing
to significantly speed up the extraction process.

Features:
- Parallel processing across multiple detectors
- Progress tracking with tqdm
- Memory-efficient processing
- Automatic error handling and reporting
- Optional resume capability (skip already processed detectors)

Performance improvements:
- ~4-8x faster on multi-core systems (depending on CPU cores)
- Better resource utilization
- Comprehensive logging
"""

import os
import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
import time
from typing import Tuple, Optional, List
import traceback

# Progress bar
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("Warning: tqdm not installed. Install with 'pip install tqdm' for progress bars.")

from euclid_defocus.general_tools import dfs
from euclid_defocus import MasterTableBuilder


def process_single_detector(
    nids_pos: int,
    type_focus: str,
    filter_mag_min: float = 12,
    filter_mag_max: Optional[float] = None,
    crop_size: int = 16,
    skip_existing: bool = False,
    verbose: bool = False
) -> Tuple[int, bool, str]:
    """
    Process a single detector and save its master table.
    
    Parameters:
        nids_pos: Detector ID (e.g., 11, 12, etc.)
        type_focus: 'focus' or 'finefocus'
        filter_mag_min: Minimum magnitude filter
        filter_mag_max: Maximum magnitude filter
        crop_size: Size of star crops
        skip_existing: If True, skip if output files already exist
        verbose: Print detailed progress
        
    Returns:
        Tuple of (nids_pos, success, message)
    """
    try:
        # Check if already processed (skip_existing mode)
        if skip_existing:
            builder_check = MasterTableBuilder(type_focus=type_focus, extended=True)
            suffix = '_ext'
            filename = f"master_table_detector_{nids_pos}{suffix}.h5"
            filepath = os.path.join(builder_check.base_path, filename)
            
            if os.path.exists(filepath):
                return (nids_pos, True, f"Skipped (already exists)")
        
        # Load dataframe for this process
        df = dfs['full'][type_focus]
        
        # Create builder
        builder = MasterTableBuilder(type_focus=type_focus, extended=True)
        
        # Process and save
        start_time = time.time()
        master_table, per_obs_row_map, filenames, observation_index_info = builder.save_table(
            df_index=df,
            detector_id=nids_pos,
            filter_mag_max=filter_mag_max,
            filter_mag_min=filter_mag_min,
            crop_size=crop_size,
            verbose=verbose
        )
        elapsed = time.time() - start_time
        
        n_sources = len(master_table) if hasattr(master_table, '__len__') else 0
        return (nids_pos, True, f"Success: {n_sources} sources in {elapsed:.1f}s")
        
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        if verbose:
            error_msg += f"\n{traceback.format_exc()}"
        return (nids_pos, False, error_msg)


def process_detector_wrapper(args):
    """Wrapper for multiprocessing (unpacks tuple of arguments)."""
    return process_single_detector(*args)


def extract_all_detectors_parallel(
    type_focus_list: List[str] = ['focus', 'finefocus'],
    filter_mag_min: float = 12,
    filter_mag_max: Optional[float] = None,
    crop_size: int = 16,
    n_workers: Optional[int] = None,
    skip_existing: bool = False,
    verbose: bool = False
):
    """
    Extract Gaia sources for all detectors using parallel processing.
    
    Parameters:
        type_focus_list: List of focus types to process
        filter_mag_min: Minimum magnitude filter
        filter_mag_max: Maximum magnitude filter
        crop_size: Size of star crops
        n_workers: Number of parallel workers (None = auto-detect)
        skip_existing: If True, skip detectors that already have output files
        verbose: Print detailed progress for each detector
    """
    # Determine number of workers
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)  # Leave one core free
    
    print(f"\n{'='*70}")
    print(f"OPTIMIZED GAIA SOURCE EXTRACTION")
    print(f"{'='*70}")
    print(f"Focus types: {type_focus_list}")
    print(f"Filter magnitude: {filter_mag_min} - {filter_mag_max if filter_mag_max else 'None'}")
    print(f"Crop size: {crop_size}x{crop_size}")
    print(f"Parallel workers: {n_workers}")
    print(f"Skip existing: {skip_existing}")
    print(f"{'='*70}\n")
    
    overall_start = time.time()
    
    for type_focus in type_focus_list:
        print(f"\n{'='*70}")
        print(f"Processing: {type_focus}")
        print(f"{'='*70}\n")
        
        # Get list of detectors
        df = dfs['full'][type_focus]
        detector_ids = sorted(df['nids_pos'].unique())
        
        print(f"Found {len(detector_ids)} detectors: {detector_ids}\n")
        
        # Prepare arguments for each detector
        args_list = [
            (det_id, type_focus, filter_mag_min, filter_mag_max, crop_size, skip_existing, verbose)
            for det_id in detector_ids
        ]
        
        # Process in parallel
        start_time = time.time()
        
        if n_workers == 1:
            # Serial processing (useful for debugging)
            print("Running in SERIAL mode (n_workers=1)...")
            results = []
            iterator = tqdm(args_list, desc=f"{type_focus}") if HAS_TQDM else args_list
            for args in iterator:
                result = process_single_detector(*args)
                results.append(result)
                if not HAS_TQDM:
                    print(f"  Detector {args[0]}: {result[2]}")
        else:
            # Parallel processing
            print(f"Running in PARALLEL mode with {n_workers} workers...")
            with Pool(processes=n_workers) as pool:
                if HAS_TQDM:
                    # With progress bar
                    results = list(tqdm(
                        pool.imap(process_detector_wrapper, args_list),
                        total=len(args_list),
                        desc=f"{type_focus}"
                    ))
                else:
                    # Without progress bar
                    results = pool.map(process_detector_wrapper, args_list)
                    for det_id, success, msg in results:
                        print(f"  Detector {det_id}: {msg}")
        
        elapsed = time.time() - start_time
        
        # Summary for this focus type
        n_success = sum(1 for _, success, _ in results if success)
        n_failed = len(results) - n_success
        
        print(f"\n{'-'*70}")
        print(f"Summary for {type_focus}:")
        print(f"  Total detectors: {len(results)}")
        print(f"  Successful: {n_success}")
        print(f"  Failed: {n_failed}")
        print(f"  Time: {elapsed:.1f}s ({elapsed/len(results):.1f}s per detector)")
        print(f"{'-'*70}")
        
        # Print failures if any
        if n_failed > 0:
            print(f"\nFailed detectors for {type_focus}:")
            for det_id, success, msg in results:
                if not success:
                    print(f"  Detector {det_id}: {msg}")
    
    overall_elapsed = time.time() - overall_start
    
    print(f"\n{'='*70}")
    print(f"EXTRACTION COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {overall_elapsed:.1f}s ({overall_elapsed/60:.1f} minutes)")
    print(f"{'='*70}\n")


def main():
    """Main entry point with command-line argument parsing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract Gaia sources for all detectors (optimized parallel version)"
    )
    parser.add_argument(
        '--focus-types',
        nargs='+',
        default=['focus', 'finefocus'],
        choices=['focus', 'finefocus'],
        help="Focus types to process (default: both)"
    )
    parser.add_argument(
        '--filter-mag-min',
        type=float,
        default=10,
        help="Minimum magnitude filter (default: 10)"
    )
    parser.add_argument(
        '--filter-mag-max',
        type=float,
        default=None,
        help="Maximum magnitude filter (default: None)"
    )
    parser.add_argument(
        '--crop-size',
        type=int,
        default=16,
        help="Size of star crops (default: 16)"
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help="Number of parallel workers (default: auto-detect)"
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help="Skip detectors that already have output files"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Print detailed progress for each detector"
    )
    parser.add_argument(
        '--serial',
        action='store_true',
        help="Run in serial mode (no parallelization, useful for debugging)"
    )
    
    args = parser.parse_args()
    
    # Override workers to 1 if serial mode
    n_workers = 1 if args.serial else args.workers
    
    # Run extraction
    extract_all_detectors_parallel(
        type_focus_list=args.focus_types,
        filter_mag_min=args.filter_mag_min,
        filter_mag_max=args.filter_mag_max,
        crop_size=args.crop_size,
        n_workers=n_workers,
        skip_existing=args.skip_existing,
        verbose=args.verbose
    )


if __name__ == "__main__":
    # You can either run with command-line arguments or modify this section
    
    # Option 1: Use command-line arguments
    main()
    
    # Option 2: Run directly with specific parameters (comment out main() above)
    # extract_all_detectors_parallel(
    #     type_focus_list=['focus', 'finefocus'],
    #     filter_mag_min=12,
    #     filter_mag_max=None,
    #     crop_size=16,
    #     n_workers=None,  # Auto-detect
    #     skip_existing=False,
    #     verbose=False
    # )
