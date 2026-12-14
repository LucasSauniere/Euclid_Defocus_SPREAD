import numpy as np 
import pandas as pd

from netCDF4 import Dataset
import os

from .config import code_path, dbbuilder_path, dbbuilder_root_path, data_path

import h5py
from astropy.table import Table

class GaiaTableManager:
    
    IMAGE_COLUMN = 'star_crops'
    
    def __init__(self, type_focus, verbose=False):
        if type_focus not in ['focus', 'finefocus']:
            raise ValueError("type_focus must be 'focus' or 'finefocus'")
        
        self.type_focus = type_focus
        self.verbose = verbose
        self.base_path = os.path.join(data_path, 'Raw_Gaia_tables', type_focus)
        os.makedirs(self.base_path, exist_ok=True)
    
    def _get_hdf5_path(self, lv1_filename):
        h5_filename = lv1_filename.replace('.lv1', '_tab.h5')
        return os.path.join(self.base_path, h5_filename)
    
    def save_table(self, gaia_table, lv1_filename):
        if self.verbose:
            print(f"\n=== SAVE TABLE DEBUG ===")
            print(f"Input table type: {type(gaia_table)}")
            print(f"Input table shape: {len(gaia_table)} rows")
        
        h5_path = self._get_hdf5_path(lv1_filename)
        
        if hasattr(gaia_table, 'to_pandas'):
            if self.verbose:
                print("Converting astropy Table to DataFrame...")
            df = self._astropy_to_dataframe(gaia_table)
        else:
            if self.verbose:
                print("Already a DataFrame, copying...")
            df = gaia_table.copy()
        
        if self.verbose:
            print(f"DataFrame shape: {df.shape}")
            print(f"DataFrame columns: {list(df.columns)}")
        
        has_images = self.IMAGE_COLUMN in df.columns
        if self.verbose:
            print(f"Has images column: {has_images}")
        
        try:
            with h5py.File(h5_path, 'w') as f:
                f.attrs['n_rows'] = len(df)
                f.attrs['type_focus'] = self.type_focus
                f.attrs['has_images'] = has_images
                
                if has_images:
                    if self.verbose:
                        print("Saving images...")
                    star_crops = df[self.IMAGE_COLUMN]
                    tabular_columns = [col for col in df.columns if col != self.IMAGE_COLUMN]
                    self._save_images(f, star_crops)
                    tabular_df = df[tabular_columns]
                else:
                    tabular_df = df
                    tabular_columns = list(df.columns)
                
                if self.verbose:
                    print(f"Saving {len(tabular_columns)} tabular columns...")
                tabular_group = f.create_group('tabular_data')
                null_masks_group = f.create_group('null_masks')
                
                for col_name in tabular_columns:
                    if self.verbose:
                        print(f"  Saving column: {col_name}")
                    self._save_column(tabular_group, null_masks_group, col_name, tabular_df[col_name])
                
                f.attrs['column_names'] = list(df.columns)
            
            print(f"✓ Saved Gaia table to: {h5_path}")
            
        except Exception as e:
            print(f"✗ Error in save_table: {str(e)}")
            raise Exception(f"Failed to save HDF5 file {h5_path}: {str(e)}")
    
    def _astropy_to_dataframe(self, astropy_table):
        if self.verbose:
            print("\n=== ASTROPY TO DATAFRAME DEBUG ===")
            print(f"Number of columns: {len(astropy_table.colnames)}")
        
        data_dict = {}
        
        for col_name in astropy_table.colnames:
            if self.verbose:
                print(f"\nProcessing column: {col_name}")
            col_data = astropy_table[col_name]
            
            if self.verbose:
                print(f"  Type: {type(col_data)}")
                print(f"  Has mask attr: {hasattr(col_data, 'mask')}")
                print(f"  Has data attr: {hasattr(col_data, 'data')}")
            
            if hasattr(col_data, 'mask') and hasattr(col_data, 'data'):
                if self.verbose:
                    print(f"  Is masked array")
                    print(f"  Data dtype: {col_data.data.dtype}")
                
                # Check if mask has any True values
                has_masked_values = False
                if hasattr(col_data.mask, 'any'):
                    has_masked_values = col_data.mask.any()
                elif isinstance(col_data.mask, np.ndarray):
                    has_masked_values = col_data.mask.any()
                elif col_data.mask is not np.ma.nomask:
                    has_masked_values = True
                
                if self.verbose:
                    print(f"  Has masked values: {has_masked_values}")
                
                if col_name == self.IMAGE_COLUMN:
                    if self.verbose:
                        print(f"  Converting images to list...")
                    data_dict[col_name] = [col_data.data[i] if not col_data.mask[i] else None 
                                          for i in range(len(col_data))]
                else:
                    # Handle different dtypes appropriately
                    if np.issubdtype(col_data.data.dtype, np.integer):
                        if self.verbose:
                            print(f"  Integer masked column")
                        if has_masked_values:
                            if self.verbose:
                                print(f"  Has actual masked values - converting to float")
                            # First convert to float, then fill with NaN
                            filled = col_data.data.astype(np.float64)
                            filled[col_data.mask] = np.nan
                        else:
                            if self.verbose:
                                print(f"  No masked values - using data directly")
                            filled = col_data.data
                        data_dict[col_name] = filled
                    elif np.issubdtype(col_data.data.dtype, np.floating):
                        if self.verbose:
                            print(f"  Float masked column")
                        filled = col_data.filled(fill_value=np.nan)
                        data_dict[col_name] = filled
                    elif col_data.data.dtype == np.bool_:
                        if self.verbose:
                            print(f"  Boolean masked column")
                        if has_masked_values:
                            # Convert to object array with None for masked values
                            filled = np.array([None if col_data.mask[i] else col_data.data[i] 
                                             for i in range(len(col_data))], dtype=object)
                        else:
                            filled = col_data.data
                        data_dict[col_name] = filled
                    else:
                        # String or other types
                        if self.verbose:
                            print(f"  Other type masked column")
                        filled = col_data.filled(fill_value='')
                        data_dict[col_name] = filled
                    
                    if self.verbose:
                        print(f"  Filled dtype: {data_dict[col_name].dtype}")
            else:
                if self.verbose:
                    print(f"  Not a masked array")
                if hasattr(col_data, 'data'):
                    if self.verbose:
                        print(f"  Has data attribute, dtype: {col_data.data.dtype}")
                    if col_name == self.IMAGE_COLUMN:
                        data_dict[col_name] = list(col_data.data)
                    else:
                        data_dict[col_name] = col_data.data
                else:
                    if self.verbose:
                        print(f"  Converting to array/list...")
                    if col_name == self.IMAGE_COLUMN:
                        data_dict[col_name] = list(col_data)
                    else:
                        data_dict[col_name] = np.array(col_data)
        
        if self.verbose:
            print("\nCreating DataFrame...")
        df = pd.DataFrame(data_dict)
        if self.verbose:
            print(f"DataFrame created with shape: {df.shape}")
        return df
    
    def _save_images(self, h5file, star_crops):
        if self.verbose:
            print("\n=== SAVE IMAGES DEBUG ===")
            print(f"Number of image entries: {len(star_crops)}")
        
        if len(star_crops) == 0:
            if self.verbose:
                print("No images to save")
            return
        
        valid_images = []
        valid_indices = []
        
        for idx, img in enumerate(star_crops.values):
            if img is not None and not (isinstance(img, float) and np.isnan(img)):
                valid_images.append(img)
                valid_indices.append(idx)
        
        if self.verbose:
            print(f"Valid images: {len(valid_images)} out of {len(star_crops)}")
        
        if len(valid_images) == 0:
            if self.verbose:
                print("Warning: No valid images to save")
            return
        
        images_array = np.stack(valid_images)
        if self.verbose:
            print(f"Stacked images shape: {images_array.shape}")
        
        h5file.create_dataset('star_crops', data=images_array, compression='gzip', 
                             compression_opts=9, shuffle=True)
        h5file.create_dataset('star_crops_indices', data=np.array(valid_indices, dtype=np.int64),
                             compression='gzip')
        
        h5file['star_crops'].attrs['image_shape'] = images_array.shape[1:]
        h5file['star_crops'].attrs['dtype'] = str(images_array.dtype)
        h5file['star_crops'].attrs['n_images'] = len(images_array)
        h5file['star_crops'].attrs['total_rows'] = len(star_crops)
        
        if self.verbose:
            print(f"✓ Images saved")
    
    def _save_column(self, group, null_masks_group, col_name, col_data):
        if self.verbose:
            print(f"\n=== SAVE COLUMN DEBUG: {col_name} ===")
            print(f"  Series dtype: {col_data.dtype}")
            print(f"  Series shape: {col_data.shape}")
        
        null_mask = pd.isna(col_data).values
        has_nulls = null_mask.any()
        if self.verbose:
            print(f"  Has nulls: {has_nulls} ({null_mask.sum()} nulls)")
        
        data_array = col_data.values
        if self.verbose:
            print(f"  Array dtype after .values: {data_array.dtype}")
        
        if data_array.dtype == np.float64 or data_array.dtype == np.float32:
            if self.verbose:
                print(f"  Float column - keeping as is")
        elif np.issubdtype(data_array.dtype, np.integer):
            if self.verbose:
                print(f"  Integer column")
            if has_nulls:
                if self.verbose:
                    print(f"  Converting integer with nulls to float64")
                if data_array.dtype == np.int64:
                    data_array = data_array.astype(np.float64)
                else:
                    data_array = data_array.astype(np.float32)
                if self.verbose:
                    print(f"  New dtype: {data_array.dtype}")
        elif data_array.dtype == np.bool_:
            if self.verbose:
                print(f"  Boolean column")
            if has_nulls:
                if self.verbose:
                    print(f"  Converting boolean with nulls to int8")
                new_array = np.full(len(data_array), -1, dtype=np.int8)
                new_array[~null_mask] = data_array[~null_mask].astype(np.int8)
                data_array = new_array
                if self.verbose:
                    print(f"  New dtype: {data_array.dtype}")
        elif data_array.dtype.kind in ('U', 'S', 'O'):
            if self.verbose:
                print(f"  String/object column")
            # Convert to string array and encode as bytes for HDF5
            str_array = np.array([str(x) if not pd.isna(x) else '' for x in data_array])
            data_array = str_array.astype('S')
            if self.verbose:
                print(f"  New dtype: {data_array.dtype}")
        
        if self.verbose:
            print(f"  Final dtype before saving: {data_array.dtype}")
        group.create_dataset(col_name, data=data_array, compression='gzip', compression_opts=9)
        
        if has_nulls:
            null_masks_group.create_dataset(col_name, data=null_mask, compression='gzip', 
                                           compression_opts=9)
        
        if self.verbose:
            print(f"  ✓ Column saved")

    def load_table(self, lv1_filename, as_astropy=False, include_images=True):
        h5_path = self._get_hdf5_path(lv1_filename)
        
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Gaia table file does not exist: {h5_path}")
        
        try:
            with h5py.File(h5_path, 'r') as f:
                n_rows = f.attrs['n_rows']
                column_names = list(f.attrs['column_names'])
                has_images = f.attrs.get('has_images', False)
                
                data_dict = {}
                tabular_group = f['tabular_data']
                null_masks_group = f.get('null_masks', None)
                
                for col_name in tabular_group.keys():
                    data_array = tabular_group[col_name][...]
                    
                    if null_masks_group is not None and col_name in null_masks_group:
                        null_mask = null_masks_group[col_name][...]
                        if data_array.dtype in (np.float32, np.float64):
                            data_array[null_mask] = np.nan
                        elif data_array.dtype == np.int8 and np.any(data_array == -1):
                            bool_array = data_array.astype(object)
                            bool_array[null_mask] = None
                            bool_array[~null_mask] = data_array[~null_mask].astype(bool)
                            data_array = bool_array
                    
                    data_dict[col_name] = data_array
                
                if include_images and has_images and 'star_crops' in f:
                    images_array = f['star_crops'][...]
                    indices = f['star_crops_indices'][...]
                    total_rows = f['star_crops'].attrs['total_rows']
                    
                    full_images = [None] * total_rows
                    for idx, img in zip(indices, images_array):
                        full_images[idx] = img
                    
                    data_dict[self.IMAGE_COLUMN] = full_images
                
                available_columns = [col for col in column_names if col in data_dict]
                df = pd.DataFrame(data_dict)[available_columns]
            
            print(f"Loaded Gaia table from: {h5_path}")
            print(f"  - {len(df)} rows, {len(df.columns)} columns")
            
            if as_astropy:
                return Table.from_pandas(df)
            
            return df
            
        except Exception as e:
            raise Exception(f"Error loading HDF5 file {h5_path}: {str(e)}")
    
    def load_images_only(self, lv1_filename):
        h5_path = self._get_hdf5_path(lv1_filename)
        
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Gaia table file does not exist: {h5_path}")
        
        with h5py.File(h5_path, 'r') as f:
            if 'star_crops' not in f:
                raise ValueError(f"No images found in {h5_path}")
            
            images_array = f['star_crops'][...]
            indices = f['star_crops_indices'][...]
            total_rows = f['star_crops'].attrs['total_rows']
            
            full_images = [None] * total_rows
            for idx, img in zip(indices, images_array):
                full_images[idx] = img
            
            print(f"Loaded {len(images_array)} valid images (total rows: {total_rows})")
            return full_images
    
    def table_exists(self, lv1_filename):
        h5_path = self._get_hdf5_path(lv1_filename)
        return os.path.exists(h5_path)
    
    def get_table_info(self, lv1_filename):
        h5_path = self._get_hdf5_path(lv1_filename)
        
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Gaia table file does not exist: {h5_path}")
        
        with h5py.File(h5_path, 'r') as f:
            info = {
                'n_rows': f.attrs['n_rows'],
                'type_focus': f.attrs['type_focus'],
                'has_images': f.attrs.get('has_images', False),
                'column_names': list(f.attrs['column_names']),
                'file_size_mb': os.path.getsize(h5_path) / (1024 * 1024)
            }
            
            if 'star_crops' in f:
                info['image_shape'] = tuple(f['star_crops'].attrs['image_shape'])
                info['n_images'] = f['star_crops'].attrs['n_images']
                info['total_rows'] = f['star_crops'].attrs['total_rows']
                info['image_dtype'] = f['star_crops'].attrs['dtype']
            
            if 'tabular_data' in f:
                info['n_tabular_columns'] = len(f['tabular_data'].keys())
            
            if 'null_masks' in f:
                info['columns_with_nulls'] = list(f['null_masks'].keys())
        
        return info


# Add center positions to `df_finefocus` and `df_focus`
def extract_bbox_center(coords):
    # Doubt about the way the coordinates are extracted,
    # but it seems to be inverted.
    """Extract center coordinates from bounding box string"""
    [x_s,y_s],[x_e,y_e] = coords
    return [(x_s + x_e) / 2, (y_s + y_e) / 2]


def get_path_optimized(filename, dataframe):
    """
    Get the path to the file based on its name and focus type.
    Optimized version that caches directory listings.
    """
    from datetime import datetime, timedelta
    import os
    
    folder_name = str(dataframe['date'].iloc[0]).split(' ')[0].replace('-','')
    
    # Cache to store directory listings to avoid repeated os.listdir calls
    if not hasattr(get_path_optimized, 'dir_cache'):
        get_path_optimized.dir_cache = {}
    
    max_days_to_check = 15  # Reasonable limit to prevent infinite loops
    days_checked = 0
    
    while days_checked < max_days_to_check:
        folder_path = os.path.join(dbbuilder_path, folder_name)
        # print(folder_path)
        
        # Check cache first
        if folder_path not in get_path_optimized.dir_cache:
            try:
                get_path_optimized.dir_cache[folder_path] = set(os.listdir(folder_path))
            except (FileNotFoundError, PermissionError):
                # If folder doesn't exist, skip to next day
                date = datetime.strptime(folder_name, '%Y%m%d')
                date = date + timedelta(days=1)
                folder_name = date.strftime('%Y%m%d')
                days_checked += 1
                continue
        
        # Check if filename exists in cached directory listing
        if filename in get_path_optimized.dir_cache[folder_path]:
            return os.path.join('/dbbuilder_raw_data', 'FLIGHT','LV1',f"{folder_name}")
        
        # Move to next day
        date = datetime.strptime(folder_name, '%Y%m%d')
        date = date + timedelta(days=1)
        folder_name = date.strftime('%Y%m%d')
        days_checked += 1
    
    raise FileNotFoundError(f"File {filename} not found after checking {max_days_to_check} days")

def get_dataframes(which, use_cache=True, focus_types=('focus', 'finefocus')):
    """
    Load the raw dataframes for focus and finefocus.
    Uses disk cache to avoid expensive CSV processing on repeated loads.
    
    Parameters:
    -----------
    which : str
        Either 'crop' or 'full'
    use_cache : bool
        If True, load from cache if available and save to cache after processing
    
    Returns:
    --------
    tuple : (df_focus, df_finefocus)
    """
    # Existing callers still get the focus/finefocus pair by default.
    focus_types = tuple(focus_types)
    if not focus_types or any(focus not in ('focus', 'finefocus') for focus in focus_types):
        raise ValueError('Choose focus, finefocus, or both')
    cache_dir = os.path.join(data_path, 'Dataframes')
    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
    list_dfs = []
    for type_focus in focus_types:
        # Check if cached version exists
        cache_file = os.path.join(cache_dir, f'{type_focus}_{which}.pkl')
        
        if use_cache and os.path.exists(cache_file):
            # Load from cache
            try:
                df_raw = pd.read_pickle(cache_file)
                # print(f"✓ Loaded {type_focus} ({which}) from cache")
                list_dfs.append(df_raw)
                continue
            except Exception as e:
                print(f"Warning: Failed to load cache {cache_file}: {e}")
                print("Regenerating from CSV...")
        
        # Process from CSV (original code)
        df_raw = pd.read_csv(os.path.join(data_path,'file_listing',which,f"{type_focus.capitalize()}_listing.csv"))

        if which == 'full':
            df_raw = df_raw[['exposure_start','nids_pos','lv1_URL','lv1_filename','test_id']].copy()
            dtypes = [str, np.int64, str, str, np.int64]
            df_raw = df_raw.rename(columns={'exposure_start': 'date',})

        else : 
            df_raw = df_raw.copy()
            dtypes = [str,np.int64,np.float64,np.float64,np.float64,np.float64,np.float64,np.float64,np.float64,np.float64,np.float64,np.float64,str,str,np.int64,np.array,np.int64,np.int64,str,str]
            df_raw = df_raw.rename(columns={'source': 'lv1_filename',})
            df_raw = df_raw.rename(columns={'utc': 'date',})


        for key,dtype in zip(df_raw.keys(),dtypes):
            if key=='psf_boundingbox':
                df_raw[key]=df_raw[key].apply(lambda x: np.array(x.replace('(','').replace(')','').replace(' ','').split(','), dtype=float).reshape((2, 2)))
            else : 
                df_raw[key] = df_raw[key].astype(dtype)

        focus_values = np.append(np.insert(np.arange(-50,50+10,10), 0, 0), 0) if type_focus == 'focus' \
                            else np.append(np.insert(np.arange(-10,10+2,2), 0, 0), 0)
        df_raw['defocus'] = df_raw['test_id'].map(dict(zip(np.sort(df_raw['test_id'].unique()), focus_values)))
        df_raw['defocus'] = df_raw['defocus'].astype(np.int64)

        if which == "crop": 
            df_raw['pos'] = df_raw['psf_boundingbox'].apply(extract_bbox_center)

            df_raw[['pos_y', 'pos_z']] = pd.DataFrame(df_raw['pos'].apply(lambda x: x if isinstance(x, list) else [np.nan, np.nan]).tolist(), index=df_raw.index)

            # Create path column as it doesn't exist in crop data
            df_raw["lv1_URL"] = df_raw["lv1_filename"].apply(lambda x: get_path_optimized(x, df_raw))

        df_raw['date'] = pd.to_datetime(df_raw['date'])
        df_raw['date'] = df_raw['date'].dt.round('1s') # Round to the nearest second

        # Create another column using also the path 
        df_raw['lv1_path'] = df_raw.apply(lambda row: os.path.join(dbbuilder_root_path, row['lv1_URL'].lstrip('/'), row['lv1_filename']), axis=1)

        df_raw = df_raw.reset_index(drop=True)
        
        # Save to cache
        if use_cache:
            try:
                df_raw.to_pickle(cache_file)
                print(f"✓ Saved {type_focus} ({which}) to cache: {cache_file}")
            except Exception as e:
                print(f"Warning: Failed to save cache {cache_file}: {e}")

        list_dfs.append(df_raw)
    return tuple(list_dfs)

# Lazy loading - dataframes are loaded only when accessed
_df_cache = {}

def _load_crop_dfs():
    """Load crop dataframes if not already cached"""
    if 'df_focus' not in _df_cache:
        _df_cache['df_focus'], _df_cache['df_finefocus'] = get_dataframes('crop')

def _load_full_dfs():
    """Load full dataframes if not already cached"""
    if 'df_full_focus' not in _df_cache:
        _df_cache['df_full_focus'], _df_cache['df_full_finefocus'] = get_dataframes('full')

class _LazyLoader:
    """Simple lazy loader that acts like the actual dataframe once loaded"""
    def __init__(self, loader_func, cache_key):
        self._loader_func = loader_func
        self._cache_key = cache_key
        self._loaded = False
    
    def _ensure_loaded(self):
        if not self._loaded:
            self._loader_func()
            self._loaded = True
    
    def __getattr__(self, name):
        self._ensure_loaded()
        return getattr(_df_cache[self._cache_key], name)
    
    def __getitem__(self, key):
        self._ensure_loaded()
        return _df_cache[self._cache_key][key]
    
    def __repr__(self):
        self._ensure_loaded()
        return repr(_df_cache[self._cache_key])
    
    def __str__(self):
        self._ensure_loaded()
        return str(_df_cache[self._cache_key])
    
    def __len__(self):
        self._ensure_loaded()
        return len(_df_cache[self._cache_key])

df_focus = _LazyLoader(_load_crop_dfs, 'df_focus')
df_finefocus = _LazyLoader(_load_crop_dfs, 'df_finefocus')
df_full_focus = _LazyLoader(_load_full_dfs, 'df_full_focus')
df_full_finefocus = _LazyLoader(_load_full_dfs, 'df_full_finefocus')

# For dfs dictionary, use a dict with lazy loading
class _LazyDfsDict(dict):
    def __getitem__(self, key):
        if key == 'crop':
            return {'focus': df_focus, 'finefocus': df_finefocus}
        elif key == 'full':
            return {'focus': df_full_focus, 'finefocus': df_full_finefocus}
        else:
            raise KeyError(key)

dfs = _LazyDfsDict()


############################################## DATABASE CREATION ##################################################################################


def get_path(filename,focus='finefocus'):
    """
    Get the path to the file based on its name and focus type.
    """
    dataframe = df_finefocus if focus == 'finefocus' else df_focus
    from datetime import datetime,timedelta ; import os
    folder_name = str(dataframe['date'].iloc[0]).split(' ')[0].replace('-','')
    # print(folder_name)
    found = filename in os.listdir(os.path.join(dbbuilder_path,str(folder_name)))

    while not found:
        # Convert utc to date using datetime module
        date = datetime.strptime(folder_name, '%Y%m%d')
        date = date+timedelta(days=1)
        # Convert new_date to string
        folder_name = date.strftime('%Y%m%d')
        found = filename in os.listdir(dbbuilder_path+str(folder_name)+'/')

    return str(folder_name)+'/'+filename


def get_psf(data,coords):
    """
    Extracts a subregion from the given 2D data array based on specified coordinates.

    Args:
        data (numpy.ndarray): A 2D array representing the data from which the subregion is extracted.
        coords (list): A list of two coordinate pairs defining the subregion. 
                        The format is [[x_s, y_s], [x_e, y_e]], where:
                        - [x_s, y_s] are the starting coordinates (top-left corner).
                        - [x_e, y_e] are the ending coordinates (bottom-right corner).

    Returns:
        numpy.ndarray: A 2D array representing the extracted subregion of the input data.

    Note:
        The coordinates are expected to be in the format of integers or convertible to integers.
        The slicing assumes the coordinates are provided in the correct order, 
        with y_e > y_s and x_e > x_s for proper extraction.
    """
    [x_s,y_s],[x_e,y_e] = coords
    return data[int(y_e):int(y_s),int(x_e):int(x_s)]


def get_psfdatasets():
    """
    Load the PSF datasets for focus and finefocus.
    """
    list_datasets = []
    for type_focus in ['finefocus','focus']:
        path_dataset = os.path.join(data_path, 'psfs_william', f'{type_focus.capitalize()}.nc')
        if not os.path.exists(path_dataset):
            raise FileNotFoundError(f"PSF dataset not found: {path_dataset}")
        else :
            # print(f"Loading PSF dataset from: {path_dataset}")
            ncfile = Dataset(path_dataset,mode='r',format='NETCDF4') 
            all_psfs = ncfile.variables['all_psfs'][:,:,:]
            size_psf = ncfile.dimensions['size_psf'].size
            list_datasets.append((all_psfs, size_psf))
    return list_datasets[0],list_datasets[1], size_psf

# REMOVED - Now using lazy loading

# Lazy loading for PSF datasets - only load when accessed
_psf_cache = {}

def _load_psf_datasets():
    """Load PSF datasets if not already cached"""
    if 'all_psfs_finefocus' not in _psf_cache:
        # print("Loading PSF datasets...")
        _psf_cache['all_psfs_finefocus'], _psf_cache['all_psfs_focus'], _psf_cache['size_psf'] = get_psfdatasets()
        # print("✓ PSF datasets loaded")

class _LazyPSF:
    """Lazy loader for PSF arrays that loads on first access"""
    def __init__(self, cache_key):
        self._cache_key = cache_key
    
    def __getitem__(self, key):
        _load_psf_datasets()
        return _psf_cache[self._cache_key][key]
    
    def __getattr__(self, name):
        _load_psf_datasets()
        return getattr(_psf_cache[self._cache_key], name)
    
    def __array__(self):
        """Allow numpy operations"""
        _load_psf_datasets()
        return _psf_cache[self._cache_key]
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache[self._cache_key])
    
    @property
    def shape(self):
        _load_psf_datasets()
        return _psf_cache[self._cache_key].shape

class _LazySizePSF:
    """Lazy loader for size_psf that loads on first access"""
    def __int__(self):
        _load_psf_datasets()
        return int(_psf_cache['size_psf'])
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache['size_psf'])
    
    def __eq__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] == other
    
    def __gt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] > other
    
    def __lt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] < other
    
    def __ge__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] >= other
    
    def __le__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] <= other
    
    def __add__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] + other
    
    def __sub__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] - other
    
    def __mul__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] * other
    
    def __truediv__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] / other

all_psfs_finefocus = _LazyPSF('all_psfs_finefocus')
all_psfs_focus = _LazyPSF('all_psfs_focus')
size_psf = _LazySizePSF()

from astropy.io import fits

# Old version with old environment
# def get_data(filename):
#     """
#     Read the data from a lv1 file and return the image data.
#     """
#     hdul = fits.open(filename)
#     data = hdul[1].data.byteswap().newbyteorder()  # still non-contiguous
#     img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.float32)  # crop and make contiguous
#     hdul.close()
#     return img

def get_data(filename):
    """
    Read the data from a lv1 file and return the image data.
    """
    hdul = fits.open(filename)
    # Correction for NumPy 2.0 compatibility
    data = hdul[1].data.byteswap()
    
    # New method compatible with NumPy 2.0
    if hasattr(data, 'newbyteorder'):
        # NumPy < 2.0
        data = data.newbyteorder()
    else:
        # NumPy >= 2.0
        data = data.view(data.dtype.newbyteorder())
    
    img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.uint16)  # crop and make contiguous
    hdul.close()
    return img

def extract_star_crop(img, x_center, y_center, crop_size=16):
    """
    Extract a square crop around a star position.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Image array
    x_center, y_center : float
        Center coordinates of the star
    crop_size : int
        Size of the square crop (should be odd)
    
    Returns:
    --------
    crop : numpy.ndarray
        Cropped image section, or None if star is too close to edge
    """
    # if crop_size % 2 == 0:
    #     crop_size += 1  # Ensure odd size
    
    half_size = crop_size // 2
    img_height, img_width = img.shape
    
    # Convert to integer pixel coordinates
    x_int = int(round(x_center))
    y_int = int(round(y_center))
    
    # # Check if crop would be within image bounds
    # if (x_int - half_size < 0 or x_int + half_size >= img_width or
    #     y_int - half_size < 0 or y_int + half_size >= img_height):
    #     return None
    
    # Extract crop
    # crop = img[y_int - half_size:y_int + half_size + 1,
    #            x_int - half_size:x_int + half_size + 1]
    
    crop = img[y_int - half_size:y_int + half_size,
            x_int - half_size:x_int + half_size]

    return crop

# all_columns = " , ".join(list(df_finefocus.columns._data))


def clear_dataframe_cache(which=None):
    """
    Clear the cached dataframe pickle files.
    
    Parameters:
    -----------
    which : str or None
        If None, clears all caches. Otherwise, specify 'crop' or 'full' to clear specific caches.
    
    Returns:
    --------
    int : Number of cache files deleted
    """
    cache_dir = os.path.join(data_path, 'Dataframes')
    if not os.path.exists(cache_dir):
        print("No cache directory found.")
        return 0
    
    count = 0
    patterns = []
    
    if which is None:
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl', 'focus_full.pkl', 'finefocus_full.pkl']
    elif which == 'crop':
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl']
    elif which == 'full':
        patterns = ['focus_full.pkl', 'finefocus_full.pkl']
    else:
        raise ValueError("which must be None, 'crop', or 'full'")
    
    for pattern in patterns:
        cache_file = os.path.join(cache_dir, pattern)
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"✓ Deleted cache: {cache_file}")
            count += 1
    
    if count == 0:
        print("No cache files found to delete.")
    
    return count

# Lazy loading - dataframes are loaded only when accessed
_df_cache = {}

def _load_crop_dfs():
    """Load crop dataframes if not already cached"""
    if 'df_focus' not in _df_cache:
        _df_cache['df_focus'], _df_cache['df_finefocus'] = get_dataframes('crop')

def _load_full_dfs():
    """Load full dataframes if not already cached"""
    if 'df_full_focus' not in _df_cache:
        _df_cache['df_full_focus'], _df_cache['df_full_finefocus'] = get_dataframes('full')

class _LazyLoader:
    """Simple lazy loader that acts like the actual dataframe once loaded"""
    def __init__(self, loader_func, cache_key):
        self._loader_func = loader_func
        self._cache_key = cache_key
        self._loaded = False
    
    def _ensure_loaded(self):
        if not self._loaded:
            self._loader_func()
            self._loaded = True
    
    def __getattr__(self, name):
        self._ensure_loaded()
        return getattr(_df_cache[self._cache_key], name)
    
    def __getitem__(self, key):
        self._ensure_loaded()
        return _df_cache[self._cache_key][key]
    
    def __repr__(self):
        self._ensure_loaded()
        return repr(_df_cache[self._cache_key])
    
    def __str__(self):
        self._ensure_loaded()
        return str(_df_cache[self._cache_key])
    
    def __len__(self):
        self._ensure_loaded()
        return len(_df_cache[self._cache_key])

df_focus = _LazyLoader(_load_crop_dfs, 'df_focus')
df_finefocus = _LazyLoader(_load_crop_dfs, 'df_finefocus')
df_full_focus = _LazyLoader(_load_full_dfs, 'df_full_focus')
df_full_finefocus = _LazyLoader(_load_full_dfs, 'df_full_finefocus')

# For dfs dictionary, use a dict with lazy loading
class _LazyDfsDict(dict):
    def __getitem__(self, key):
        if key == 'crop':
            return {'focus': df_focus, 'finefocus': df_finefocus}
        elif key == 'full':
            return {'focus': df_full_focus, 'finefocus': df_full_finefocus}
        else:
            raise KeyError(key)

dfs = _LazyDfsDict()


############################################## DATABASE CREATION ##################################################################################


def get_path(filename,focus='finefocus'):
    """
    Get the path to the file based on its name and focus type.
    """
    dataframe = df_finefocus if focus == 'finefocus' else df_focus
    from datetime import datetime,timedelta ; import os
    folder_name = str(dataframe['date'].iloc[0]).split(' ')[0].replace('-','')
    # print(folder_name)
    found = filename in os.listdir(os.path.join(dbbuilder_path,str(folder_name)))

    while not found:
        # Convert utc to date using datetime module
        date = datetime.strptime(folder_name, '%Y%m%d')
        date = date+timedelta(days=1)
        # Convert new_date to string
        folder_name = date.strftime('%Y%m%d')
        found = filename in os.listdir(dbbuilder_path+str(folder_name)+'/')

    return str(folder_name)+'/'+filename


def get_psf(data,coords):
    """
    Extracts a subregion from the given 2D data array based on specified coordinates.

    Args:
        data (numpy.ndarray): A 2D array representing the data from which the subregion is extracted.
        coords (list): A list of two coordinate pairs defining the subregion. 
                        The format is [[x_s, y_s], [x_e, y_e]], where:
                        - [x_s, y_s] are the starting coordinates (top-left corner).
                        - [x_e, y_e] are the ending coordinates (bottom-right corner).

    Returns:
        numpy.ndarray: A 2D array representing the extracted subregion of the input data.

    Note:
        The coordinates are expected to be in the format of integers or convertible to integers.
        The slicing assumes the coordinates are provided in the correct order, 
        with y_e > y_s and x_e > x_s for proper extraction.
    """
    [x_s,y_s],[x_e,y_e] = coords
    return data[int(y_e):int(y_s),int(x_e):int(x_s)]


def get_psfdatasets():
    """
    Load the PSF datasets for focus and finefocus.
    """
    list_datasets = []
    for type_focus in ['finefocus','focus']:
        path_dataset = os.path.join(data_path, 'psfs_william', f'{type_focus.capitalize()}.nc')
        if not os.path.exists(path_dataset):
            raise FileNotFoundError(f"PSF dataset not found: {path_dataset}")
        else :
            # print(f"Loading PSF dataset from: {path_dataset}")
            ncfile = Dataset(path_dataset,mode='r',format='NETCDF4') 
            all_psfs = ncfile.variables['all_psfs'][:,:,:]
            size_psf = ncfile.dimensions['size_psf'].size
            list_datasets.append((all_psfs, size_psf))
    return list_datasets[0],list_datasets[1], size_psf

# REMOVED - Duplicate, now using lazy loading
# all_psfs_finefocus, all_psfs_focus, size_psf = get_psfdatasets()

# Lazy loading for PSF datasets - only load when accessed
_psf_cache = {}

def _load_psf_datasets():
    """Load PSF datasets if not already cached"""
    if 'all_psfs_finefocus' not in _psf_cache:
        # print("Loading PSF datasets...")
        _psf_cache['all_psfs_finefocus'], _psf_cache['all_psfs_focus'], _psf_cache['size_psf'] = get_psfdatasets()
        # print("✓ PSF datasets loaded")

class _LazyPSF:
    """Lazy loader for PSF arrays that loads on first access"""
    def __init__(self, cache_key):
        self._cache_key = cache_key
    
    def __getitem__(self, key):
        _load_psf_datasets()
        return _psf_cache[self._cache_key][key]
    
    def __getattr__(self, name):
        _load_psf_datasets()
        return getattr(_psf_cache[self._cache_key], name)
    
    def __array__(self):
        """Allow numpy operations"""
        _load_psf_datasets()
        return _psf_cache[self._cache_key]
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache[self._cache_key])
    
    @property
    def shape(self):
        _load_psf_datasets()
        return _psf_cache[self._cache_key].shape

class _LazySizePSF:
    """Lazy loader for size_psf that loads on first access"""
    def __int__(self):
        _load_psf_datasets()
        return int(_psf_cache['size_psf'])
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache['size_psf'])
    
    def __eq__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] == other
    
    def __gt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] > other
    
    def __lt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] < other
    
    def __ge__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] >= other
    
    def __le__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] <= other
    
    def __add__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] + other
    
    def __sub__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] - other
    
    def __mul__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] * other
    
    def __truediv__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] / other

all_psfs_finefocus = _LazyPSF('all_psfs_finefocus')
all_psfs_focus = _LazyPSF('all_psfs_focus')
size_psf = _LazySizePSF()

from astropy.io import fits

# Old version with old environment
# def get_data(filename):
#     """
#     Read the data from a lv1 file and return the image data.
#     """
#     hdul = fits.open(filename)
#     data = hdul[1].data.byteswap().newbyteorder()  # still non-contiguous
#     img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.float32)  # crop and make contiguous
#     hdul.close()
#     return img

def get_data(filename):
    """
    Read the data from a lv1 file and return the image data.
    """
    hdul = fits.open(filename)
    # Correction for NumPy 2.0 compatibility
    data = hdul[1].data.byteswap()
    
    # New method compatible with NumPy 2.0
    if hasattr(data, 'newbyteorder'):
        # NumPy < 2.0
        data = data.newbyteorder()
    else:
        # NumPy >= 2.0
        data = data.view(data.dtype.newbyteorder())
    
    img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.uint16)  # crop and make contiguous
    hdul.close()
    return img

def extract_star_crop(img, x_center, y_center, crop_size=16):
    """
    Extract a square crop around a star position.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Image array
    x_center, y_center : float
        Center coordinates of the star
    crop_size : int
        Size of the square crop (should be odd)
    
    Returns:
    --------
    crop : numpy.ndarray
        Cropped image section, or None if star is too close to edge
    """
    # if crop_size % 2 == 0:
    #     crop_size += 1  # Ensure odd size
    
    half_size = crop_size // 2
    img_height, img_width = img.shape
    
    # Convert to integer pixel coordinates
    x_int = int(round(x_center))
    y_int = int(round(y_center))
    
    # # Check if crop would be within image bounds
    # if (x_int - half_size < 0 or x_int + half_size >= img_width or
    #     y_int - half_size < 0 or y_int + half_size >= img_height):
    #     return None
    
    # Extract crop
    # crop = img[y_int - half_size:y_int + half_size + 1,
    #            x_int - half_size:x_int + half_size + 1]
    
    crop = img[y_int - half_size:y_int + half_size,
            x_int - half_size:x_int + half_size]

    return crop

# all_columns = " , ".join(list(df_finefocus.columns._data))


def clear_dataframe_cache(which=None):
    """
    Clear the cached dataframe pickle files.
    
    Parameters:
    -----------
    which : str or None
        If None, clears all caches. Otherwise, specify 'crop' or 'full' to clear specific caches.
    
    Returns:
    --------
    int : Number of cache files deleted
    """
    cache_dir = os.path.join(data_path, 'Dataframes')
    if not os.path.exists(cache_dir):
        print("No cache directory found.")
        return 0
    
    count = 0
    patterns = []
    
    if which is None:
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl', 'focus_full.pkl', 'finefocus_full.pkl']
    elif which == 'crop':
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl']
    elif which == 'full':
        patterns = ['focus_full.pkl', 'finefocus_full.pkl']
    else:
        raise ValueError("which must be None, 'crop', or 'full'")
    
    for pattern in patterns:
        cache_file = os.path.join(cache_dir, pattern)
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"✓ Deleted cache: {cache_file}")
            count += 1
    
    if count == 0:
        print("No cache files found to delete.")
    
    return count

# Lazy loading - dataframes are loaded only when accessed
_df_cache = {}

def _load_crop_dfs():
    """Load crop dataframes if not already cached"""
    if 'df_focus' not in _df_cache:
        _df_cache['df_focus'], _df_cache['df_finefocus'] = get_dataframes('crop')

def _load_full_dfs():
    """Load full dataframes if not already cached"""
    if 'df_full_focus' not in _df_cache:
        _df_cache['df_full_focus'], _df_cache['df_full_finefocus'] = get_dataframes('full')

class _LazyLoader:
    """Simple lazy loader that acts like the actual dataframe once loaded"""
    def __init__(self, loader_func, cache_key):
        self._loader_func = loader_func
        self._cache_key = cache_key
        self._loaded = False
    
    def _ensure_loaded(self):
        if not self._loaded:
            self._loader_func()
            self._loaded = True
    
    def __getattr__(self, name):
        self._ensure_loaded()
        return getattr(_df_cache[self._cache_key], name)
    
    def __getitem__(self, key):
        self._ensure_loaded()
        return _df_cache[self._cache_key][key]
    
    def __repr__(self):
        self._ensure_loaded()
        return repr(_df_cache[self._cache_key])
    
    def __str__(self):
        self._ensure_loaded()
        return str(_df_cache[self._cache_key])
    
    def __len__(self):
        self._ensure_loaded()
        return len(_df_cache[self._cache_key])

df_focus = _LazyLoader(_load_crop_dfs, 'df_focus')
df_finefocus = _LazyLoader(_load_crop_dfs, 'df_finefocus')
df_full_focus = _LazyLoader(_load_full_dfs, 'df_full_focus')
df_full_finefocus = _LazyLoader(_load_full_dfs, 'df_full_finefocus')

# For dfs dictionary, use a dict with lazy loading
class _LazyDfsDict(dict):
    def __getitem__(self, key):
        if key == 'crop':
            return {'focus': df_focus, 'finefocus': df_finefocus}
        elif key == 'full':
            return {'focus': df_full_focus, 'finefocus': df_full_finefocus}
        else:
            raise KeyError(key)

dfs = _LazyDfsDict()


############################################## DATABASE CREATION ##################################################################################


def get_path(filename,focus='finefocus'):
    """
    Get the path to the file based on its name and focus type.
    """
    dataframe = df_finefocus if focus == 'finefocus' else df_focus
    from datetime import datetime,timedelta ; import os
    folder_name = str(dataframe['date'].iloc[0]).split(' ')[0].replace('-','')
    # print(folder_name)
    found = filename in os.listdir(os.path.join(dbbuilder_path,str(folder_name)))

    while not found:
        # Convert utc to date using datetime module
        date = datetime.strptime(folder_name, '%Y%m%d')
        date = date+timedelta(days=1)
        # Convert new_date to string
        folder_name = date.strftime('%Y%m%d')
        found = filename in os.listdir(dbbuilder_path+str(folder_name)+'/')

    return str(folder_name)+'/'+filename


def get_psf(data,coords):
    """
    Extracts a subregion from the given 2D data array based on specified coordinates.

    Args:
        data (numpy.ndarray): A 2D array representing the data from which the subregion is extracted.
        coords (list): A list of two coordinate pairs defining the subregion. 
                        The format is [[x_s, y_s], [x_e, y_e]], where:
                        - [x_s, y_s] are the starting coordinates (top-left corner).
                        - [x_e, y_e] are the ending coordinates (bottom-right corner).

    Returns:
        numpy.ndarray: A 2D array representing the extracted subregion of the input data.

    Note:
        The coordinates are expected to be in the format of integers or convertible to integers.
        The slicing assumes the coordinates are provided in the correct order, 
        with y_e > y_s and x_e > x_s for proper extraction.
    """
    [x_s,y_s],[x_e,y_e] = coords
    return data[int(y_e):int(y_s),int(x_e):int(x_s)]


def get_psfdatasets():
    """
    Load the PSF datasets for focus and finefocus.
    """
    list_datasets = []
    for type_focus in ['finefocus','focus']:
        path_dataset = os.path.join(data_path, 'psfs_william', f'{type_focus.capitalize()}.nc')
        if not os.path.exists(path_dataset):
            raise FileNotFoundError(f"PSF dataset not found: {path_dataset}")
        else :
            # print(f"Loading PSF dataset from: {path_dataset}")
            ncfile = Dataset(path_dataset,mode='r',format='NETCDF4') 
            all_psfs = ncfile.variables['all_psfs'][:,:,:]
            size_psf = ncfile.dimensions['size_psf'].size
            list_datasets.append((all_psfs, size_psf))
    return list_datasets[0],list_datasets[1], size_psf

# REMOVED - Duplicate, now using lazy loading
# all_psfs_finefocus, all_psfs_focus, size_psf = get_psfdatasets()

# Lazy loading for PSF datasets - only load when accessed
_psf_cache = {}

def _load_psf_datasets():
    """Load PSF datasets if not already cached"""
    if 'all_psfs_finefocus' not in _psf_cache:
        # print("Loading PSF datasets...")
        _psf_cache['all_psfs_finefocus'], _psf_cache['all_psfs_focus'], _psf_cache['size_psf'] = get_psfdatasets()
        # print("✓ PSF datasets loaded")

class _LazyPSF:
    """Lazy loader for PSF arrays that loads on first access"""
    def __init__(self, cache_key):
        self._cache_key = cache_key
    
    def __getitem__(self, key):
        _load_psf_datasets()
        return _psf_cache[self._cache_key][key]
    
    def __getattr__(self, name):
        _load_psf_datasets()
        return getattr(_psf_cache[self._cache_key], name)
    
    def __array__(self):
        """Allow numpy operations"""
        _load_psf_datasets()
        return _psf_cache[self._cache_key]
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache[self._cache_key])
    
    @property
    def shape(self):
        _load_psf_datasets()
        return _psf_cache[self._cache_key].shape

class _LazySizePSF:
    """Lazy loader for size_psf that loads on first access"""
    def __int__(self):
        _load_psf_datasets()
        return int(_psf_cache['size_psf'])
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache['size_psf'])
    
    def __eq__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] == other
    
    def __gt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] > other
    
    def __lt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] < other
    
    def __ge__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] >= other
    
    def __le__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] <= other
    
    def __add__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] + other
    
    def __sub__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] - other
    
    def __mul__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] * other
    
    def __truediv__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] / other

all_psfs_finefocus = _LazyPSF('all_psfs_finefocus')
all_psfs_focus = _LazyPSF('all_psfs_focus')
size_psf = _LazySizePSF()

from astropy.io import fits

# Old version with old environment
# def get_data(filename):
#     """
#     Read the data from a lv1 file and return the image data.
#     """
#     hdul = fits.open(filename)
#     data = hdul[1].data.byteswap().newbyteorder()  # still non-contiguous
#     img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.float32)  # crop and make contiguous
#     hdul.close()
#     return img

def get_data(filename):
    """
    Read the data from a lv1 file and return the image data.
    """
    hdul = fits.open(filename)
    # Correction for NumPy 2.0 compatibility
    data = hdul[1].data.byteswap()
    
    # New method compatible with NumPy 2.0
    if hasattr(data, 'newbyteorder'):
        # NumPy < 2.0
        data = data.newbyteorder()
    else:
        # NumPy >= 2.0
        data = data.view(data.dtype.newbyteorder())
    
    img = np.ascontiguousarray(data[4:-4, 4:-4], dtype=np.uint16)  # crop and make contiguous
    hdul.close()
    return img

def extract_star_crop(img, x_center, y_center, crop_size=16):
    """
    Extract a square crop around a star position.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Image array
    x_center, y_center : float
        Center coordinates of the star
    crop_size : int
        Size of the square crop (should be odd)
    
    Returns:
    --------
    crop : numpy.ndarray
        Cropped image section, or None if star is too close to edge
    """
    # if crop_size % 2 == 0:
    #     crop_size += 1  # Ensure odd size
    
    half_size = crop_size // 2
    img_height, img_width = img.shape
    
    # Convert to integer pixel coordinates
    x_int = int(round(x_center))
    y_int = int(round(y_center))
    
    # # Check if crop would be within image bounds
    # if (x_int - half_size < 0 or x_int + half_size >= img_width or
    #     y_int - half_size < 0 or y_int + half_size >= img_height):
    #     return None
    
    # Extract crop
    # crop = img[y_int - half_size:y_int + half_size + 1,
    #            x_int - half_size:x_int + half_size + 1]
    
    crop = img[y_int - half_size:y_int + half_size,
            x_int - half_size:x_int + half_size]

    return crop

# all_columns = " , ".join(list(df_finefocus.columns._data))


def clear_dataframe_cache(which=None):
    """
    Clear the cached dataframe pickle files.
    
    Parameters:
    -----------
    which : str or None
        If None, clears all caches. Otherwise, specify 'crop' or 'full' to clear specific caches.
    
    Returns:
    --------
    int : Number of cache files deleted
    """
    cache_dir = os.path.join(data_path, 'Dataframes')
    if not os.path.exists(cache_dir):
        print("No cache directory found.")
        return 0
    
    count = 0
    patterns = []
    
    if which is None:
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl', 'focus_full.pkl', 'finefocus_full.pkl']
    elif which == 'crop':
        patterns = ['focus_crop.pkl', 'finefocus_crop.pkl']
    elif which == 'full':
        patterns = ['focus_full.pkl', 'finefocus_full.pkl']
    else:
        raise ValueError("which must be None, 'crop', or 'full'")
    
    for pattern in patterns:
        cache_file = os.path.join(cache_dir, pattern)
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"✓ Deleted cache: {cache_file}")
            count += 1
    
    if count == 0:
        print("No cache files found to delete.")
    
    return count

# Lazy loading - dataframes are loaded only when accessed
_df_cache = {}

def _load_crop_dfs():
    """Load crop dataframes if not already cached"""
    if 'df_focus' not in _df_cache:
        _df_cache['df_focus'], _df_cache['df_finefocus'] = get_dataframes('crop')

def _load_full_dfs():
    """Load full dataframes if not already cached"""
    if 'df_full_focus' not in _df_cache:
        _df_cache['df_full_focus'], _df_cache['df_full_finefocus'] = get_dataframes('full')

class _LazyLoader:
    """Simple lazy loader that acts like the actual dataframe once loaded"""
    def __init__(self, loader_func, cache_key):
        self._loader_func = loader_func
        self._cache_key = cache_key
        self._loaded = False
    
    def _ensure_loaded(self):
        if not self._loaded:
            self._loader_func()
            self._loaded = True
    
    def __getattr__(self, name):
        self._ensure_loaded()
        return getattr(_df_cache[self._cache_key], name)
    
    def __getitem__(self, key):
        self._ensure_loaded()
        return _df_cache[self._cache_key][key]
    
    def __repr__(self):
        self._ensure_loaded()
        return repr(_df_cache[self._cache_key])
    
    def __str__(self):
        self._ensure_loaded()
        return str(_df_cache[self._cache_key])
    
    def __len__(self):
        self._ensure_loaded()
        return len(_df_cache[self._cache_key])

df_focus = _LazyLoader(_load_crop_dfs, 'df_focus')
df_finefocus = _LazyLoader(_load_crop_dfs, 'df_finefocus')
df_full_focus = _LazyLoader(_load_full_dfs, 'df_full_focus')
df_full_finefocus = _LazyLoader(_load_full_dfs, 'df_full_finefocus')

# For dfs dictionary, use a dict with lazy loading
class _LazyDfsDict(dict):
    def __getitem__(self, key):
        if key == 'crop':
            return {'focus': df_focus, 'finefocus': df_finefocus}
        elif key == 'full':
            return {'focus': df_full_focus, 'finefocus': df_full_finefocus}
        else:
            raise KeyError(key)

dfs = _LazyDfsDict()


############################################## DATABASE CREATION ##################################################################################


def get_path(filename,focus='finefocus'):
    """
    Get the path to the file based on its name and focus type.
    """
    dataframe = df_finefocus if focus == 'finefocus' else df_focus
    from datetime import datetime,timedelta ; import os
    folder_name = str(dataframe['date'].iloc[0]).split(' ')[0].replace('-','')
    # print(folder_name)
    found = filename in os.listdir(os.path.join(dbbuilder_path,str(folder_name)))

    while not found:
        # Convert utc to date using datetime module
        date = datetime.strptime(folder_name, '%Y%m%d')
        date = date+timedelta(days=1)
        # Convert new_date to string
        folder_name = date.strftime('%Y%m%d')
        found = filename in os.listdir(dbbuilder_path+str(folder_name)+'/')

    return str(folder_name)+'/'+filename


def get_psf(data,coords):
    """
    Extracts a subregion from the given 2D data array based on specified coordinates.

    Args:
        data (numpy.ndarray): A 2D array representing the data from which the subregion is extracted.
        coords (list): A list of two coordinate pairs defining the subregion. 
                        The format is [[x_s, y_s], [x_e, y_e]], where:
                        - [x_s, y_s] are the starting coordinates (top-left corner).
                        - [x_e, y_e] are the ending coordinates (bottom-right corner).

    Returns:
        numpy.ndarray: A 2D array representing the extracted subregion of the input data.

    Note:
        The coordinates are expected to be in the format of integers or convertible to integers.
        The slicing assumes the coordinates are provided in the correct order, 
        with y_e > y_s and x_e > x_s for proper extraction.
    """
    [x_s,y_s],[x_e,y_e] = coords
    return data[int(y_e):int(y_s),int(x_e):int(x_s)]


def get_psfdatasets():
    """
    Load the PSF datasets for focus and finefocus.
    """
    list_datasets = []
    for type_focus in ['finefocus','focus']:
        path_dataset = os.path.join(data_path, 'psfs_william', f'{type_focus.capitalize()}.nc')
        if not os.path.exists(path_dataset):
            raise FileNotFoundError(f"PSF dataset not found: {path_dataset}")
        else :
            # print(f"Loading PSF dataset from: {path_dataset}")
            ncfile = Dataset(path_dataset,mode='r',format='NETCDF4') 
            all_psfs = ncfile.variables['all_psfs'][:,:,:]
            size_psf = ncfile.dimensions['size_psf'].size
            list_datasets.append((all_psfs, size_psf))
    return list_datasets[0],list_datasets[1], size_psf

# REMOVED - Duplicate, now using lazy loading

# Lazy loading for PSF datasets - only load when accessed
_psf_cache = {}

def _load_psf_datasets():
    """Load PSF datasets if not already cached"""
    if 'all_psfs_finefocus' not in _psf_cache:
        # print("Loading PSF datasets...")
        _psf_cache['all_psfs_finefocus'], _psf_cache['all_psfs_focus'], _psf_cache['size_psf'] = get_psfdatasets()
        # print("✓ PSF datasets loaded")

class _LazyPSF:
    """Lazy loader for PSF arrays that loads on first access"""
    def __init__(self, cache_key):
        self._cache_key = cache_key
    
    def __getitem__(self, key):
        _load_psf_datasets()
        return _psf_cache[self._cache_key][key]
    
    def __getattr__(self, name):
        _load_psf_datasets()
        return getattr(_psf_cache[self._cache_key], name)
    
    def __array__(self):
        """Allow numpy operations"""
        _load_psf_datasets()
        return _psf_cache[self._cache_key]
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache[self._cache_key])
    
    @property
    def shape(self):
        _load_psf_datasets()
        return _psf_cache[self._cache_key].shape

class _LazySizePSF:
    """Lazy loader for size_psf that loads on first access"""
    def __int__(self):
        _load_psf_datasets()
        return int(_psf_cache['size_psf'])
    
    def __repr__(self):
        _load_psf_datasets()
        return repr(_psf_cache['size_psf'])
    
    def __eq__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] == other
    
    def __gt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] > other
    
    def __lt__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] < other
    
    def __ge__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] >= other
    
    def __le__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] <= other
    
    def __add__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] + other
    
    def __sub__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] - other
    
    def __mul__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] * other
    
    def __truediv__(self, other):
        _load_psf_datasets()
        return _psf_cache['size_psf'] / other

all_psfs_finefocus = _LazyPSF('all_psfs_finefocus')
all_psfs_focus = _LazyPSF('all_psfs_focus')
size_psf = _LazySizePSF()

from astropy.io import fits
