from euclid_defocus.general_tools import dfs, GaiaTableManager
from euclid_defocus import EuclidGaiaQuery

gaia_query = EuclidGaiaQuery(verbose=False)

for type_focus in ["finefocus", "focus"]:
    print(f"\nProcessing {type_focus} data...")
    
    # Get the appropriate dataframe
    df = dfs['full'][type_focus]
    
    # Initialize the GaiaTableManager for this focus type
    table_manager = GaiaTableManager(type_focus)
    
    # Get all unique lv1_paths from the dataframe
    unique_paths = df[['lv1_URL', 'lv1_filename', 'lv1_path']].drop_duplicates()
    
    print(f"Found {len(unique_paths)} unique files to process for {type_focus}")
    
    # Loop over all unique lv1 paths
    for index, row in unique_paths.iterrows():
        lv1_url, lv1_filename, lv1_path = row['lv1_URL'], row['lv1_filename'], row['lv1_path']
        
        print(f"Processing {lv1_filename} for type {type_focus}")
        
        # Check if table already exists
        if table_manager.table_exists(lv1_filename):
            print(f"Gaia table for {lv1_filename} already exists, skipping...\n")
            continue
        
        try:
            # Query Gaia for this image field
            gaia_table = gaia_query.query_image_field(
                lv1_filename, lv1_path,
                type_focus=type_focus,
                apply_proper_motion=True,
                extract_crops=True,
                bad_pixel_strategy="filter"
            )
            
            # Save Gaia table using the manager
            table_manager.save_table(gaia_table, lv1_filename)
            
        except Exception as e:
            print(f"Error processing {lv1_filename}: {str(e)}")
            continue

        # break

print("Gaia source extraction completed for all files!")