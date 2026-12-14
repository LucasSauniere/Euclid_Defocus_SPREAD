import multiprocessing as mp
from functools import partial
import time
from euclid_defocus.general_tools import GaiaTableManager, dfs
from euclid_defocus import EuclidGaiaQuery


def process_single_file(row_data, type_focus):
    """
    Process a single file for Gaia source extraction.
    
    Args:
        row_data: tuple containing (lv1_url, lv1_filename, lv1_path)
        type_focus: str, either "finefocus" or "focus"
    
    Returns:
        tuple: (success: bool, filename: str, message: str)
    """
    lv1_url, lv1_filename, lv1_path = row_data
    
    try:
        # Initialize objects for this process
        gaia_query = EuclidGaiaQuery(verbose=False)
        table_manager = GaiaTableManager(type_focus)
        
        print(f"Processing {lv1_filename} for type {type_focus} (PID: {mp.current_process().pid})")
        
        # Check if table already exists
        if table_manager.table_exists(lv1_filename):
            message = f"Gaia table for {lv1_filename} already exists, skipping..."
            print(message)
            return True, lv1_filename, message
        
        # Query Gaia for this image field
        gaia_table = gaia_query.query_image_field(
            lv1_filename, lv1_path, type_focus=type_focus,

            star_prob_threshold = 0.5,
            apply_proper_motion = True,
            additional_filters = None,
            custom_columns = None,
            use_all_columns = True,
            filter_binaries = True,
            extract_crops = False,
            crop_size = 16,
            filter_out_of_bounds_crops = True,
            filter_close_sources = True,
            search_method = "rectangular",
            bad_pixel_filtering = True,
            bad_pixel_strategy = "filter",
            hot_pixel_threshold = 3.0,
            correction_box_size = 3,
            min_distance_from_center = 0.0,
            background_subtraction = False,
            add_closest_temp = True
        )
        
        # Save Gaia table using the manager
        table_manager.save_table(gaia_table, lv1_filename)
        
        message = f"Successfully processed {lv1_filename}"
        print(message)
        return True, lv1_filename, message
        
    except Exception as e:
        error_message = f"Error processing {lv1_filename}: {str(e)}"
        print(error_message)
        return False, lv1_filename, error_message


def process_focus_type_parallel(type_focus, max_workers=None):
    """
    Process all files for a given focus type in parallel.
    
    Args:
        type_focus: str, either "finefocus" or "focus"
        max_workers: int, maximum number of parallel processes. If None, uses cpu_count()
    """
    print(f"\nProcessing {type_focus} data in parallel...")
    
    # Get the appropriate dataframe
    df = dfs['full'][type_focus]
    # df = df[df['nids_pos']==11]
    
    # Get all unique lv1_paths from the dataframe
    unique_paths = df[['lv1_URL', 'lv1_filename', 'lv1_path']].drop_duplicates()
    
    print(f"Found {len(unique_paths)} unique files to process for {type_focus}")
    
    if len(unique_paths) == 0:
        print(f"No files to process for {type_focus}")
        return
    
    # Prepare data for parallel processing
    file_data = [(row['lv1_URL'], row['lv1_filename'], row['lv1_path']) 
                 for _, row in unique_paths.iterrows()]
    
    # Set up parallel processing
    if max_workers is None:
        max_workers = min(mp.cpu_count(), len(file_data))
    
    print(f"Using {max_workers} parallel processes")
    
    start_time = time.time()
    
    # Create a partial function with type_focus fixed
    process_func = partial(process_single_file, type_focus=type_focus)
    
    # Process files in parallel
    with mp.Pool(processes=max_workers) as pool:
        results = pool.map(process_func, file_data)
    
    # Analyze results
    successful = sum(1 for success, _, _ in results if success)
    failed = len(results) - successful
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\n{type_focus.capitalize()} processing completed:")
    print(f"  - Successfully processed: {successful} files")
    print(f"  - Failed: {failed} files")
    print(f"  - Total time: {elapsed_time:.2f} seconds")
    print(f"  - Average time per file: {elapsed_time/len(results):.2f} seconds")
    
    # Print failed files for debugging
    if failed > 0:
        print(f"\nFailed files for {type_focus}:")
        for success, filename, message in results:
            if not success:
                print(f"  - {filename}: {message}")


def main():
    """
    Main function to process both focus types in parallel.
    """
    print("Starting parallel Gaia source extraction...")
    print(f"Available CPU cores: {mp.cpu_count()}")
    
    # You can adjust max_workers here to control the number of parallel processes
    # Use None to use all available cores, or set a specific number
    # max_workers = None  # or set to a specific number like 4, 8, etc.
    max_workers = 4
    
    total_start_time = time.time()
    
    # Process each focus type
    for type_focus in ["focus","finefocus"]:
    # for type_focus in ["focus"]:
    # for type_focus in ["finefocus"]:
        process_focus_type_parallel(type_focus, max_workers=max_workers)
    
    total_end_time = time.time()
    total_elapsed_time = total_end_time - total_start_time
    
    print(f"\nTotal processing time for all focus types: {total_elapsed_time:.2f} seconds")
    print("Parallel Gaia source extraction completed for all files!")


if __name__ == "__main__":
    # Set multiprocessing start method to 'spawn' for better compatibility
    # This is especially important on macOS
    mp.set_start_method('spawn', force=True)
    main()
