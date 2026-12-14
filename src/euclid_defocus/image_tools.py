import pandas as pd
import numpy as np
import os
import pickle
import json
from typing import Dict, List, Tuple, Any, Optional


# Detector orientation correction
def load_detector_orientation_lookup(data_path: Optional[str] = None) -> Dict[str, Tuple[bool, bool]]:
    """
    Load the detector orientation lookup table.
    
    Parameters:
    -----------
    data_path : str, optional
        Path to the data directory. If None, uses the default from config.
    
    Returns:
    --------
    dict : Dictionary mapping detector_id (as string) to (flip_lr, flip_ud) tuple
    
    Note:
    -----
    Keys are strings (e.g., '11', '23') for JSON compatibility.
    The correction function handles both int and str inputs.
    """
    if data_path is None:
        from euclid_defocus.config import data_path as default_data_path
        data_path = default_data_path
    
    json_path = os.path.join(data_path, 'detector_orientation_lookup.json')
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"Orientation lookup file not found at {json_path}. "
            "Run the 3c_Detectors_Orientation.ipynb notebook first to generate it."
        )
    
    with open(json_path, 'r') as f:
        orientation_dict = json.load(f)
    
    # Convert to tuple format (keys remain as strings from JSON)
    lookup = {
        detector_id: (info['flip_lr'], info['flip_ud'])
        for detector_id, info in orientation_dict.items()
    }
    
    return lookup


def correct_image_orientation(
    img: np.ndarray, 
    nids_pos: Any, 
    orientation_lookup: Optional[Dict[str, Tuple[bool, bool]]] = None
) -> np.ndarray:
    """
    Correct the orientation of an image based on its detector position.
    
    This function applies the necessary flips (left-right and/or up-down) to ensure
    all detector images have consistent orientation based on WCS analysis.
    
    Parameters:
    -----------
    img : numpy.ndarray
        Input image to be corrected (2D array)
    nids_pos : int or str
        Detector position ID (e.g., 11, 23, 44 or '11', '23', '44')
    orientation_lookup : dict, optional
        Dictionary mapping detector_id (as string) to (flip_lr, flip_ud) tuple.
        If None, loads from the default location.
    
    Returns:
    --------
    numpy.ndarray
        Corrected image with proper orientation
    
    Raises:
    -------
    ValueError
        If nids_pos is not found in orientation lookup
    FileNotFoundError
        If orientation lookup file is not found
    
    Examples:
    ---------
    >>> from euclid_defocus.image_tools import correct_image_orientation
    >>> corrected_img = correct_image_orientation(img, 23)
    >>> corrected_img = correct_image_orientation(img, '23')  # Also works
    """
    if orientation_lookup is None:
        orientation_lookup = load_detector_orientation_lookup()
    
    # Convert to string for lookup (JSON keys are strings)
    nids_pos_str = str(nids_pos)
    
    if nids_pos_str not in orientation_lookup:
        raise ValueError(
            f"Detector {nids_pos} not found in orientation lookup. "
            f"Available detectors: {sorted(orientation_lookup.keys(), key=lambda x: int(x))}"
        )
    
    flip_lr, flip_ud = orientation_lookup[nids_pos_str]
    corrected_img = img.copy()
    
    # Apply flips as needed
    if flip_lr:
        corrected_img = np.fliplr(corrected_img)
    
    if flip_ud:
        corrected_img = np.flipud(corrected_img)
    
    return corrected_img


def batch_correct_images(
    images: Dict[str, np.ndarray],
    detector_ids: Dict[str, Any],
    orientation_lookup: Optional[Dict[str, Tuple[bool, bool]]] = None
) -> Dict[str, np.ndarray]:
    """
    Correct orientation for multiple images.
    
    Parameters:
    -----------
    images : dict
        Dictionary mapping image keys to image arrays
    detector_ids : dict
        Dictionary mapping the same image keys to detector IDs (int or str)
    orientation_lookup : dict, optional
        Orientation lookup table. If None, loads from default location.
    
    Returns:
    --------
    dict : Dictionary mapping image keys to corrected image arrays
    
    Examples:
    ---------
    >>> images = {'img1': img1_array, 'img2': img2_array}
    >>> detector_ids = {'img1': 11, 'img2': 23}
    >>> corrected = batch_correct_images(images, detector_ids)
    """
    if orientation_lookup is None:
        orientation_lookup = load_detector_orientation_lookup()
    
    corrected_images = {}
    for key, img in images.items():
        if key not in detector_ids:
            raise ValueError(f"No detector ID provided for image '{key}'")
        
        detector_id = detector_ids[key]
        corrected_images[key] = correct_image_orientation(img, detector_id, orientation_lookup)
    
    return corrected_images


class MasterTableBuilder:
    """
    Class to build and enhance master tables for star analysis.
    """
    
    def __init__(self, type_focus: str, extended: bool = False):
        """
        Initialize the MasterTableBuilder.
        
        Parameters:
        -----------
        type_focus : str
            Type of focus ('focus' or 'finefocus')
        extended : bool, default=False
            If True, save/load extended tables (one row per crop) with '_ext' suffix
        """
        self.type_focus = type_focus
        self.extended = extended
        from euclid_defocus.general_tools import GaiaTableManager
        from euclid_defocus.config import data_path
        self.table_manager = GaiaTableManager(type_focus)
        self.base_path = os.path.join(data_path, 'Euclid_Master_tables', type_focus)
        os.makedirs(self.base_path, exist_ok=True)
    
    @staticmethod
    def detect_saturation(star_crop: np.ndarray, saturation_threshold: float = 65535.0) -> bool:
        """
        Detect if a star crop contains saturated pixels.
        
        Parameters:
        -----------
        star_crop : np.ndarray
            Star crop image (2D array)
        saturation_threshold : float, default=65535.0
            Pixel value threshold for saturation (default for 16-bit images)
            
        Returns:
        --------
        bool
            True if at least one pixel is saturated, False otherwise
        """
        if star_crop is None or star_crop.size == 0:
            return False
        
        return np.any(star_crop >= saturation_threshold)
    
    @staticmethod
    def detect_multiple_sources(
        star_crop: np.ndarray,
        detection_threshold_sigma: float = 5.0,
        min_separation_pixels: int = 5,
        background_percentile: float = 25.0
    ) -> bool:
        """
        Detect if a star crop contains multiple sources.
        
        This method uses a simple peak detection algorithm:
        1. Estimate background from lower percentile
        2. Compute threshold as background + sigma * std
        3. Find local maxima above threshold
        4. Check if multiple peaks are separated by minimum distance
        
        Parameters:
        -----------
        star_crop : np.ndarray
            Star crop image (2D array)
        detection_threshold_sigma : float, default=5.0
            Number of standard deviations above background for detection
        min_separation_pixels : int, default=5
            Minimum separation in pixels between sources
        background_percentile : float, default=25.0
            Percentile for background estimation
            
        Returns:
        --------
        bool
            True if multiple sources detected, False otherwise
        """
        if star_crop is None or star_crop.size == 0:
            return False
        
        try:
            # Estimate background and noise
            background = np.percentile(star_crop, background_percentile)
            std = np.std(star_crop[star_crop < np.percentile(star_crop, 50)])
            
            if std == 0:
                return False
            
            # Threshold for detection
            threshold = background + detection_threshold_sigma * std
            
            # Create binary mask of pixels above threshold
            above_threshold = star_crop > threshold
            
            if not np.any(above_threshold):
                return False
            
            # Label connected regions using scipy
            from scipy import ndimage
            labeled, num_features = ndimage.label(above_threshold)
            
            if num_features <= 1:
                return False
            
            # Find centroids of each region
            centroids = ndimage.center_of_mass(star_crop, labeled, range(1, num_features + 1))
            
            if len(centroids) <= 1:
                return False
            
            # Check if peaks are separated by minimum distance
            centroids = np.array(centroids)
            
            # Compute pairwise distances
            for i in range(len(centroids)):
                for j in range(i + 1, len(centroids)):
                    dist = np.sqrt(np.sum((centroids[i] - centroids[j])**2))
                    if dist >= min_separation_pixels:
                        # Found two sources separated enough
                        return True
            
            return False
            
        except Exception:
            # If detection fails, assume single source
            return False
    
    def add_quality_flags(
        self,
        master_table: pd.DataFrame,
        saturation_threshold: float = 65535.0,
        detection_threshold_sigma: float = 5.0,
        min_separation_pixels: int = 5,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Add quality flags to master table based on star crop analysis.
        
        For non-extended tables (with star_crops_dict), flags are set to True if
        ANY crop for that source shows the issue.
        
        For extended tables (with star_crop), flags are set per individual crop.
        
        Parameters:
        -----------
        master_table : pd.DataFrame
            Master table with star_crops_dict or star_crop column
        saturation_threshold : float, default=65535.0
            Pixel value threshold for saturation
        detection_threshold_sigma : float, default=5.0
            Detection threshold for multiple sources (in sigma)
        min_separation_pixels : int, default=5
            Minimum pixel separation for multiple sources
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Master table with added flag_saturation and flag_multiple_sources columns
        """
        if verbose:
            print(f"Adding quality flags to master table...")
        
        # Check if extended or regular table
        is_extended = 'star_crop' in master_table.columns
        
        if is_extended:
            # Extended table: one flag per row (one crop per row)
            flag_saturation = []
            flag_multiple_sources = []
            
            for idx, row in master_table.iterrows():
                crop = row['star_crop']
                
                # Check saturation
                is_saturated = self.detect_saturation(crop, saturation_threshold)
                flag_saturation.append(is_saturated)
                
                # Check multiple sources
                has_multiple = self.detect_multiple_sources(
                    crop,
                    detection_threshold_sigma,
                    min_separation_pixels
                )
                flag_multiple_sources.append(has_multiple)
            
            master_table['flag_saturation'] = flag_saturation
            master_table['flag_multiple_sources'] = flag_multiple_sources
            
            if verbose:
                n_saturated = sum(flag_saturation)
                n_multiple = sum(flag_multiple_sources)
                print(f"  Saturation flagged: {n_saturated}/{len(master_table)} crops ({n_saturated/len(master_table)*100:.1f}%)")
                print(f"  Multiple sources flagged: {n_multiple}/{len(master_table)} crops ({n_multiple/len(master_table)*100:.1f}%)")
        
        else:
            # Regular table: check all crops in star_crops_dict
            if 'star_crops_dict' not in master_table.columns:
                raise ValueError("master_table must have either 'star_crop' or 'star_crops_dict' column")
            
            flag_saturation = []
            flag_multiple_sources = []
            
            for idx, row in master_table.iterrows():
                crops_dict = row['star_crops_dict']
                
                # Check all crops for this source
                has_saturation = False
                has_multiple_sources = False
                
                for test_id, crops in crops_dict.items():
                    # crops is an array of shape (n_obs, H, W)
                    for crop in crops:
                        if self.detect_saturation(crop, saturation_threshold):
                            has_saturation = True
                        
                        if self.detect_multiple_sources(
                            crop,
                            detection_threshold_sigma,
                            min_separation_pixels
                        ):
                            has_multiple_sources = True
                        
                        # Early exit if both flags are True
                        if has_saturation and has_multiple_sources:
                            break
                    
                    if has_saturation and has_multiple_sources:
                        break
                
                flag_saturation.append(has_saturation)
                flag_multiple_sources.append(has_multiple_sources)
            
            master_table['flag_saturation'] = flag_saturation
            master_table['flag_multiple_sources'] = flag_multiple_sources
            
            if verbose:
                n_saturated = sum(flag_saturation)
                n_multiple = sum(flag_multiple_sources)
                print(f"  Saturation flagged: {n_saturated}/{len(master_table)} sources ({n_saturated/len(master_table)*100:.1f}%)")
                print(f"  Multiple sources flagged: {n_multiple}/{len(master_table)} sources ({n_multiple/len(master_table)*100:.1f}%)")
        
        return master_table
    
    def build_master_table_with_xy_per_sequence(
        self,
        df_index: pd.DataFrame,
        detector_id: Any,
        filter_mag_max: Optional[float] = 18,
        filter_mag_min: Optional[float] = 10,
        verbose: bool = True,
    ):
        """
        Build master table (one row per source) and attach, for each row, per-sequence
        corrected coordinates:
          - sequence_index = test_id
          - observation_index = i-th observation for that test_id (sorted by time_col or filename)

        master_table gains two columns:
          - x_corrected_dict: dict[test_id] -> np.ndarray shape (n_obs(test_id),)
          - y_corrected_dict: dict[test_id] -> np.ndarray shape (n_obs(test_id),)

        Returns:
          - master_table: DataFrame with source rows + x/y dict columns
          - per_obs_row_map: dict[lv1_filename] -> Series mapping source_id -> row_index (within its file)
          - filenames: list of lv1 filenames considered for this detector
          - observation_index_info: dict[test_id] -> list of (lv1_filename, observation_index)
        """
        source_id_column = 'source_id'
        time_col = 'date'

        # 1) Filter to this detector
        df_det = df_index[df_index['nids_pos'] == detector_id].copy()
        if df_det.empty:
            raise ValueError(f"No entries found for detector_id={detector_id}")

        # 2) Require needed columns
        required = {'lv1_filename', 'test_id'}
        missing = required - set(df_det.columns)
        if missing:
            raise ValueError(f"df_index is missing required columns: {missing}")

        # 3) Sort within each test_id to build observation_index
        sort_key = time_col if (time_col and time_col in df_det.columns) else 'lv1_filename'
        if time_col and time_col not in df_det.columns and verbose:
            print(f"Warning: time_col '{time_col}' not found; sorting by lv1_filename instead.")
        df_det = df_det.sort_values(by=['test_id', sort_key]).reset_index(drop=True)
        df_det['observation_index'] = df_det.groupby('test_id').cumcount()
        # sequence_index is simply test_id (mentioned for clarity)
        df_det['sequence_index'] = df_det['test_id']

        # 4) Unique file list - SORT to ensure deterministic ordering
        filenames = sorted(df_det['lv1_filename'].dropna().unique().tolist())
        if len(filenames) == 0:
            raise ValueError("No lv1_filename entries after filtering by detector.")

        if verbose:
            print(f"Detector {detector_id}: {len(df_det)} observations over {df_det['test_id'].nunique()} test_id groups.")

        # 5) Load tables and build per-file maps and source sets
        per_obs_tables: Dict[str, pd.DataFrame] = {}
        per_obs_row_map: Dict[str, pd.Series] = {}
        source_sets_by_file: List[set] = []

        for fn in filenames:
            tbl = self.table_manager.load_table(fn)
            if source_id_column not in tbl.columns:
                raise KeyError(f"'{source_id_column}' not found in {fn}")

            if filter_mag_min is not None and 'phot_g_mean_mag' in tbl.columns:
                tbl = tbl[tbl['phot_g_mean_mag'] >= filter_mag_min].reset_index(drop=True)

            if filter_mag_max is not None and 'phot_g_mean_mag' in tbl.columns:
                tbl = tbl[tbl['phot_g_mean_mag'] <= filter_mag_max].reset_index(drop=True)


            tbl = tbl[~pd.isna(tbl[source_id_column])].reset_index(drop=True)

            for col in ('x_corrected', 'y_corrected'):
                if col not in tbl.columns:
                    raise KeyError(f"Expected column '{col}' in {fn}")

            per_obs_tables[fn] = tbl

            si = tbl[source_id_column]
            if si.duplicated().any() and verbose:
                dup_count = int(si.duplicated().sum())
                print(f"Warning: {dup_count} duplicate {source_id_column} in {fn}; keeping first.")
            si_nodup = si[~si.duplicated(keep='first')]
            row_map = pd.Series(si_nodup.index.values, index=si_nodup.values)
            per_obs_row_map[fn] = row_map
            source_sets_by_file.append(set(row_map.index.tolist()))

        # 6) Intersection across ALL observations for this detector (spanning all test_id values)
        if not source_sets_by_file:
            raise ValueError("No source sets collected.")
        common_sources = set.intersection(*source_sets_by_file) if len(source_sets_by_file) > 1 else source_sets_by_file[0]
        
        # Convert to sorted list for deterministic ordering
        common_sources_sorted = sorted(list(common_sources))

        if verbose:
            print(f"Common sources across all observations: {len(common_sources_sorted)}")

        # 7) Choose a reference file to form the row order (first in sorted filenames for determinism)
        ref_fn = filenames[0]  # Use first from sorted list for consistency
        ref_tbl = per_obs_tables[ref_fn]
        ref_row_map = per_obs_row_map[ref_fn]

        # Use the sorted common sources list for deterministic ordering
        ordered_ids = [sid for sid in common_sources_sorted if sid in ref_row_map.index]
        ref_rows_idx = [int(ref_row_map[sid]) for sid in ordered_ids]
        master_table = ref_tbl.iloc[ref_rows_idx].reset_index(drop=True)

        # Ensure integer type for source_id if possible
        if master_table[source_id_column].dtype.kind not in ('i', 'u'):
            master_table[source_id_column] = pd.to_numeric(master_table[source_id_column], errors='ignore')

        # 8) Build observation index info per test_id: ordered list of (filename, obs_idx)
        observation_index_info: Dict[Any, List[Tuple[str, int]]] = {}
        for tid, g in df_det.groupby('test_id', sort=False):
            observation_index_info[tid] = list(zip(g['lv1_filename'].tolist(), g['observation_index'].astype(int).tolist()))

        # 9) For each test_id, fill per-row arrays of x_corrected/y_corrected aligned by observation_index
        src_ids = master_table[source_id_column].to_numpy()

        # Prepare dict columns (object dtype)
        master_table['x_corrected_dict'] = [{} for _ in range(len(master_table))]
        master_table['y_corrected_dict'] = [{} for _ in range(len(master_table))]

        # Helper to fill a slice efficiently
        def fill_for_testid(test_id: Any, files_and_idx: List[Tuple[str, int]]):
            # Allocate full arrays for all rows, then attach views as dict entries
            n_obs = len(files_and_idx)
            x_all = np.zeros((len(master_table), n_obs), dtype=np.float32)
            y_all = np.zeros((len(master_table), n_obs), dtype=np.float32)

            for fn, obs_idx in files_and_idx:
                tbl = per_obs_tables[fn]
                row_map = per_obs_row_map[fn]
                # Row indices in this file for our source_id order
                idxs = [int(row_map[sid]) for sid in src_ids]
                x_all[:, obs_idx] = tbl.loc[idxs, 'x_corrected'].to_numpy(dtype=np.float32)
                y_all[:, obs_idx] = tbl.loc[idxs, 'y_corrected'].to_numpy(dtype=np.float32)

            # Attach per-row dict entries
            for i in range(len(master_table)):
                # Store arrays per test_id for this row
                master_table.at[i, 'x_corrected_dict'][test_id] = x_all[i]
                master_table.at[i, 'y_corrected_dict'][test_id] = y_all[i]

        for tid, files_and_idx in observation_index_info.items():
            fill_for_testid(tid, files_and_idx)

        if verbose:
            n_rows = len(master_table)
            n_seq = len(observation_index_info)
            print(f"Master table rows: {n_rows}. Added per-sequence x/y arrays for {n_seq} test_id groups.")

        # Share info via attrs and return
        master_table.attrs['observation_index_info'] = observation_index_info
        return master_table, per_obs_row_map, filenames, observation_index_info

    def add_star_crops(
        self,
        master_table: pd.DataFrame,
        df_index: pd.DataFrame,
        detector_id: Any,
        crop_size: int = 32,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Add star_crops_dict column to master_table.
        
        For each source and each observation in a test_id sequence, crops the image
        around the (x_corrected, y_corrected) position.
        
        Parameters:
        -----------
        master_table : pd.DataFrame
            Master table with x_corrected_dict and y_corrected_dict columns
        df_index : pd.DataFrame
            Index DataFrame containing lv1_path for each observation
        detector_id : Any
            Detector ID to filter observations
        crop_size : int, default=32
            Size of the crop (crop will be crop_size x crop_size)
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Master table with added star_crops_dict column
        """
        from euclid_defocus.general_tools import get_data
        
        # Verify required columns exist
        if 'x_corrected_dict' not in master_table.columns or 'y_corrected_dict' not in master_table.columns:
            raise ValueError("master_table must have x_corrected_dict and y_corrected_dict columns")
        
        if 'observation_index_info' not in master_table.attrs:
            raise ValueError("master_table.attrs must contain 'observation_index_info'")
        
        observation_index_info = master_table.attrs['observation_index_info']
        
        # Filter df_index to this detector and prepare mapping
        df_det = df_index[df_index['nids_pos'] == detector_id].copy()
        if df_det.empty:
            raise ValueError(f"No entries found for detector_id={detector_id}")
        
        required = {'lv1_filename', 'test_id', 'lv1_path'}
        missing = required - set(df_det.columns)
        if missing:
            raise ValueError(f"df_index is missing required columns: {missing}")
        
        # Create mapping from (test_id, observation_index) to lv1_path
        time_col = 'date'
        sort_key = time_col if (time_col and time_col in df_det.columns) else 'lv1_filename'
        df_det = df_det.sort_values(by=['test_id', sort_key]).reset_index(drop=True)
        df_det['observation_index'] = df_det.groupby('test_id').cumcount()
        
        # Build lookup: (test_id, lv1_filename) -> lv1_path
        filename_to_path = {}
        for _, row in df_det.iterrows():
            key = (row['test_id'], row['lv1_filename'])
            filename_to_path[key] = row['lv1_path']
        
        half_size = crop_size // 2
        
        # Load orientation correction for this detector
        try:
            orientation_lookup = load_detector_orientation_lookup()
            flip_lr, flip_ud = orientation_lookup[str(detector_id)]
            if verbose and (flip_lr or flip_ud):
                flips = []
                if flip_lr:
                    flips.append('L-R')
                if flip_ud:
                    flips.append('U-D')
                print(f"Detector {detector_id} orientation: will apply {', '.join(flips)} flip(s)")
        except FileNotFoundError:
            if verbose:
                print(f"Warning: Orientation lookup not found, crops will not be corrected")
            flip_lr, flip_ud = False, False
        
        # Initialize star_crops_dict column
        master_table['star_crops_dict'] = [{} for _ in range(len(master_table))]
        
        # Cache for loaded images to avoid reloading
        image_cache: Dict[str, np.ndarray] = {}
        
        if verbose:
            print(f"Adding star crops (crop_size={crop_size}) for {len(master_table)} sources...")
        
        # Process each test_id
        for test_id, files_and_idx in observation_index_info.items():
            n_obs = len(files_and_idx)
            
            if verbose:
                print(f"Processing test_id={test_id} with {n_obs} observations...")
            
            # Allocate array for all sources in this test_id
            crops_all = np.zeros((len(master_table), n_obs, crop_size, crop_size), dtype=np.uint16)
            
            # Process each observation in this test_id
            for lv1_filename, obs_idx in files_and_idx:
                # Get lv1_path
                key = (test_id, lv1_filename)
                if key not in filename_to_path:
                    raise ValueError(f"Could not find lv1_path for test_id={test_id}, filename={lv1_filename}")
                
                lv1_path = filename_to_path[key]
                
                # Load image (with caching)
                if lv1_path not in image_cache:
                    img = get_data(lv1_path)
                    image_cache[lv1_path] = img
                else:
                    img = image_cache[lv1_path]
                
                # Crop for each source
                for i in range(len(master_table)):
                    x_corrected = master_table.at[i, 'x_corrected_dict'][test_id][obs_idx]
                    y_corrected = master_table.at[i, 'y_corrected_dict'][test_id][obs_idx]
                    
                    # Convert to integer pixel coordinates
                    x = int(round(x_corrected))
                    y = int(round(y_corrected))
                    
                    # Define crop boundaries
                    x_min = max(x - half_size, 0)
                    x_max = min(x + half_size, img.shape[1])
                    y_min = max(y - half_size, 0)
                    y_max = min(y + half_size, img.shape[0])
                    
                    # Extract crop
                    crop = img[y_min:y_max, x_min:x_max]
                    
                    # Check crop size
                    if crop.shape != (crop_size, crop_size):
                        print(f"ERROR: Crop size mismatch for source row {i}, test_id={test_id}, obs_idx={obs_idx}")
                        print(f"  Expected: ({crop_size}, {crop_size}), Got: {crop.shape}")
                        print(f"  Position: x={x}, y={y}, Image shape: {img.shape}")
                        print(f"  Boundaries: x=[{x_min}:{x_max}], y=[{y_min}:{y_max}]")
                        # Fill with zeros for consistency
                        crop_padded = np.zeros((crop_size, crop_size), dtype=crop.dtype)
                        crop_padded[:crop.shape[0], :crop.shape[1]] = crop
                        crop = crop_padded
                    
                    # Apply orientation correction
                    if flip_lr:
                        crop = np.fliplr(crop)
                    if flip_ud:
                        crop = np.flipud(crop)
                    
                    crops_all[i, obs_idx] = crop.astype(np.float32)
            
            # Attach to master_table
            for i in range(len(master_table)):
                master_table.at[i, 'star_crops_dict'][test_id] = crops_all[i]
            
            if verbose:
                print(f"  Completed test_id={test_id}")
        
        if verbose:
            print(f"Star crops added successfully. Cache used {len(image_cache)} unique images.")
        
        return master_table
    
    def create_extended_table(
        self,
        master_table: pd.DataFrame,
        df_index: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Create extended table with one row per star crop (OPTIMIZED VERSION).
        
        This method explodes the master_table so that each row corresponds to a single
        star crop (16x16 image) with associated metadata including test_id, obs_id,
        and defocus value.
        
        Uses vectorized NumPy operations for 10-50x speedup compared to row-by-row iteration.
        
        Parameters:
        -----------
        master_table : pd.DataFrame
            Master table with star_crops column containing arrays of crops
        df_index : pd.DataFrame
            Index DataFrame containing observation metadata with columns:
            - test_id: Test identifier
            - nids_pos: Defocus position value
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Extended table where each row is a single crop with columns:
            - All original master_table columns (source metadata)
            - obs_id: Observation index (0, 1, 2, ...)
            - test_id: Test identifier from df_index
            - defocus: Defocus value from df_index
            - star_crop: Single 16x16 numpy array
        """
        if verbose:
            print("Creating extended table (optimized)...")
            print(f"Input master_table shape: {master_table.shape}")
        
        # Get observation_index_info from master_table attrs
        observation_index_info = master_table.attrs.get('observation_index_info', {})
        
        if not observation_index_info:
            raise ValueError("master_table must have 'observation_index_info' in attrs")
        
        # Build a mapping from test_id to defocus value
        test_id_to_defocus = {}
        for test_id in observation_index_info.keys():
            test_rows = df_index[df_index['test_id'] == test_id]
            if len(test_rows) == 0:
                if verbose:
                    print(f"Warning: test_id {test_id} not found in df_index")
                test_id_to_defocus[test_id] = None
            else:
                test_id_to_defocus[test_id] = test_rows.iloc[0]['defocus']
        
        # Handle star_crops_dict case (most common)
        if 'star_crops_dict' in master_table.columns:
            return self._create_extended_table_optimized_dict(
                master_table, observation_index_info, test_id_to_defocus, verbose
            )
        elif 'star_crops' in master_table.columns:
            # Fallback for simple array structure
            return self._create_extended_table_fallback(
                master_table, observation_index_info, test_id_to_defocus, verbose
            )
        else:
            raise ValueError("master_table must have either 'star_crops_dict' or 'star_crops' column")
    
    def _create_extended_table_optimized_dict(
        self,
        master_table: pd.DataFrame,
        observation_index_info: Dict,
        test_id_to_defocus: Dict,
        verbose: bool,
    ) -> pd.DataFrame:
        """
        Optimized implementation using vectorized operations for star_crops_dict.
        """
        # Identify columns to keep (exclude dict columns)
        cols_to_drop = ['star_crops_dict', 'x_corrected_dict', 'y_corrected_dict']
        metadata_cols = [col for col in master_table.columns if col not in cols_to_drop]
        
        # Calculate total number of extended rows
        total_rows = 0
        for test_id, obs_list in observation_index_info.items():
            total_rows += len(master_table) * len(obs_list)
        
        if verbose:
            print(f"Pre-allocating arrays for {total_rows:,} extended rows...")
        
        # Pre-allocate arrays for new columns
        obs_id_array = np.empty(total_rows, dtype=np.int32)
        test_id_array = np.empty(total_rows, dtype=object)
        defocus_array = np.empty(total_rows, dtype=np.float32)
        star_crop_array = np.empty(total_rows, dtype=object)
        
        # Pre-allocate arrays for metadata columns (replicated from master_table)
        metadata_arrays = {}
        for col in metadata_cols:
            # Determine appropriate dtype
            if master_table[col].dtype == object:
                metadata_arrays[col] = np.empty(total_rows, dtype=object)
            elif master_table[col].dtype in [np.int64, np.int32, np.int16, np.int8]:
                metadata_arrays[col] = np.empty(total_rows, dtype=master_table[col].dtype)
            elif master_table[col].dtype in [np.float64, np.float32]:
                metadata_arrays[col] = np.empty(total_rows, dtype=master_table[col].dtype)
            else:
                metadata_arrays[col] = np.empty(total_rows, dtype=object)
        
        # Fill arrays using vectorized operations where possible
        row_idx = 0
        test_ids_sorted = sorted(observation_index_info.keys())
        
        if verbose:
            print(f"Processing {len(test_ids_sorted)} test_ids...")
        
        for test_id in test_ids_sorted:
            n_obs = len(observation_index_info[test_id])
            defocus = test_id_to_defocus[test_id]
            n_sources = len(master_table)
            
            # Number of rows for this test_id
            n_rows_this_test = n_sources * n_obs
            
            # Create index arrays for this test_id block
            # For each source, we have n_obs rows
            # source_indices: [0,0,0,...,1,1,1,...,2,2,2,...] (each repeated n_obs times)
            source_indices = np.repeat(np.arange(n_sources), n_obs)
            
            # obs_indices: [0,1,2,...,0,1,2,...,0,1,2,...] (tiled n_sources times)
            obs_indices = np.tile(np.arange(n_obs), n_sources)
            
            # Fill the arrays for this test_id block
            slice_range = slice(row_idx, row_idx + n_rows_this_test)
            
            obs_id_array[slice_range] = obs_indices
            test_id_array[slice_range] = test_id
            defocus_array[slice_range] = defocus
            
            # Fill metadata columns by repeating each source's metadata n_obs times
            for col in metadata_cols:
                values = master_table[col].values
                metadata_arrays[col][slice_range] = np.repeat(values, n_obs)
            
            # Fill star_crop_array by extracting from star_crops_dict
            # Access the column directly (faster than iloc)
            star_crops_dicts = master_table['star_crops_dict'].values
            
            for i in range(n_sources):
                crops = star_crops_dicts[i][test_id]  # Array of shape (n_obs, H, W)
                
                # Fill the corresponding slice - need to assign each crop individually
                # since crops are stored as objects in the array
                start_idx = row_idx + i * n_obs
                for j in range(n_obs):
                    star_crop_array[start_idx + j] = crops[j]
            
            row_idx += n_rows_this_test
            
            if verbose and (test_ids_sorted.index(test_id) + 1) % max(1, len(test_ids_sorted) // 10) == 0:
                progress = (test_ids_sorted.index(test_id) + 1) / len(test_ids_sorted) * 100
                print(f"  Progress: {progress:.1f}% ({row_idx:,}/{total_rows:,} rows)")
        
        # Create DataFrame from arrays (much faster than from list of dicts)
        if verbose:
            print("Constructing DataFrame from arrays...")
        
        data = metadata_arrays.copy()
        data['obs_id'] = obs_id_array
        data['test_id'] = test_id_array
        data['defocus'] = defocus_array
        data['star_crop'] = star_crop_array
        
        extended_table = pd.DataFrame(data)
        
        if verbose:
            print(f"Extended table created: {extended_table.shape}")
            print(f"Columns: {list(extended_table.columns)}")
        
        return extended_table
    
    def _create_extended_table_fallback(
        self,
        master_table: pd.DataFrame,
        observation_index_info: Dict,
        test_id_to_defocus: Dict,
        verbose: bool,
    ) -> pd.DataFrame:
        """
        Fallback implementation for simple star_crops array structure.
        """
        if verbose:
            print("Using fallback method for star_crops array...")
        
        # Build a mapping from global obs_id to (test_id, defocus)
        obs_id_to_info = {}
        global_obs_id = 0
        for test_id in sorted(observation_index_info.keys()):
            obs_list = observation_index_info[test_id]
            defocus = test_id_to_defocus[test_id]
            for _ in obs_list:
                obs_id_to_info[global_obs_id] = (test_id, defocus)
                global_obs_id += 1
        
        # Explode using list comprehension (faster than loop with append)
        extended_rows = []
        
        for idx, row in master_table.iterrows():
            star_crops = row['star_crops']
            
            # Get the number of crops for this source
            if isinstance(star_crops, np.ndarray):
                if star_crops.ndim == 3:
                    n_crops = star_crops.shape[0]
                else:
                    # Single crop case
                    n_crops = 1
                    star_crops = np.array([star_crops])
            else:
                if verbose:
                    print(f"Warning: Invalid star_crops type at index {idx}: {type(star_crops)}")
                continue
            
            # Create one row per crop
            for obs_id in range(n_crops):
                # Get test_id and defocus for this obs_id
                if obs_id in obs_id_to_info:
                    test_id, defocus = obs_id_to_info[obs_id]
                else:
                    if verbose:
                        print(f"Warning: obs_id {obs_id} not found in mapping")
                    test_id = None
                    defocus = None
                
                # Create new row
                new_row = row.drop('star_crops').to_dict()
                new_row['obs_id'] = obs_id
                new_row['test_id'] = test_id
                new_row['defocus'] = defocus
                new_row['star_crop'] = star_crops[obs_id]
                
                extended_rows.append(new_row)
        
        extended_table = pd.DataFrame(extended_rows)
        
        if verbose:
            print(f"Extended table created: {extended_table.shape}")
            print(f"Columns: {list(extended_table.columns)}")
        
        return extended_table
    
    def process(
        self,
        df_index: pd.DataFrame,
        detector_id: Any,
        filter_mag_max: Optional[float] = 18,
        filter_mag_min: Optional[float] = 10,
        crop_size: int = 32,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series], List[str], Dict[Any, List[Tuple[str, int]]]]:
        """
        Complete processing: build master table with xy coordinates and add star crops.
        
        This method combines build_master_table_with_xy_per_sequence and add_star_crops
        into a single call for convenience.
        
        Parameters:
        -----------
        df_index : pd.DataFrame
            Index DataFrame containing observation metadata
        detector_id : Any
            Detector ID to process
        filter_mag_max : Optional[float], default=18
            Maximum magnitude to filter sources (None for no filtering)
        filter_mag_min : Optional[float], default=10
            Minimum magnitude to filter sources (None for no filtering)
        crop_size : int, default=32
            Size of star crops (crop_size x crop_size pixels)
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        tuple
            (master_table, per_obs_row_map, filenames, observation_index_info)
            - master_table: DataFrame with x_corrected_dict, y_corrected_dict, and star_crops_dict
            - per_obs_row_map: dict mapping lv1_filename to Series of source_id -> row_index
            - filenames: list of lv1_filenames used
            - observation_index_info: dict mapping test_id to list of (lv1_filename, observation_index)
        """
        if verbose:
            print(f"Processing detector {detector_id} (filter_mag_min={filter_mag_min}, filter_mag_max={filter_mag_max}, crop_size={crop_size})...")
        
        # Step 1: Build master table with xy coordinates
        master_table, per_obs_row_map, filenames, observation_index_info = \
            self.build_master_table_with_xy_per_sequence(
                df_index=df_index,
                detector_id=detector_id,
                filter_mag_min=filter_mag_min,
                filter_mag_max=filter_mag_max,
                verbose=verbose,
            )
        
        # Step 2: Add star crops
        master_table = self.add_star_crops(
            master_table=master_table,
            df_index=df_index,
            detector_id=detector_id,
            crop_size=crop_size,
            verbose=verbose,
        )
        
        if verbose:
            print(f"Processing complete for detector {detector_id}.")
        
        return master_table, per_obs_row_map, filenames, observation_index_info
    
    def save_table(
        self,
        df_index: pd.DataFrame,
        detector_id: Any,
        filter_mag_min: Optional[float] = 10,
        filter_mag_max: Optional[float] = 18,
        crop_size: int = 32,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series], List[str], Dict[Any, List[Tuple[str, int]]]]:
        """
        Process and save master table to HDF5 file.
        
        Parameters:
        -----------
        df_index : pd.DataFrame
            Index DataFrame containing observation metadata
        detector_id : Any
            Detector ID to process
        filter_mag_max : Optional[float], default=18
            Maximum magnitude to filter sources (None for no filtering)
        filter_mag_min : Optional[float], default=10
            Minimum magnitude to filter sources (None for no filtering)
        crop_size : int, default=32
            Size of star crops (crop_size x crop_size pixels)
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        tuple
            (master_table, per_obs_row_map, filenames, observation_index_info)
        """
        # Process the data
        master_table, per_obs_row_map, filenames, observation_index_info = self.process(
            df_index=df_index,
            detector_id=detector_id,
            filter_mag_min=filter_mag_min,
            filter_mag_max=filter_mag_max,
            crop_size=crop_size,
            verbose=verbose,
        )
        
        # If extended mode, create extended table
        if self.extended:
            if verbose:
                print("Extended mode: Converting to extended table format...")
            master_table = self.create_extended_table(
                master_table=master_table,
                df_index=df_index,
                verbose=verbose,
            )
        
        # Save to HDF5
        suffix = '_ext' if self.extended else ''
        filename = f"master_table_detector_{detector_id}{suffix}.h5"
        filepath = os.path.join(self.base_path, filename)
        
        if verbose:
            print(f"Saving master table to {filepath}...")
        
        # Save master_table to HDF5
        master_table.to_hdf(filepath, key='master_table', mode='w')
        
        # Save metadata as pickle (since HDF5 doesn't handle complex Python objects well)
        metadata = {
            'per_obs_row_map': per_obs_row_map,
            'filenames': filenames,
            'observation_index_info': observation_index_info,
            'filter_mag_min': filter_mag_min,
            'filter_mag_max': filter_mag_max,
            'crop_size': crop_size,
            'detector_id': detector_id,
        }
        
        metadata_filename = f"master_table_detector_{detector_id}{suffix}_metadata.pkl"
        metadata_filepath = os.path.join(self.base_path, metadata_filename)
        
        with open(metadata_filepath, 'wb') as f:
            pickle.dump(metadata, f)
        
        if verbose:
            print(f"Table saved successfully: {filepath}")
            print(f"Metadata saved: {metadata_filepath}")
        
        return master_table, per_obs_row_map, filenames, observation_index_info
    
    def load_table(
        self,
        detector_id: Any,
        df_index: Optional[pd.DataFrame] = None,
        fix_defocus: bool = True,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series], List[str], Dict[Any, List[Tuple[str, int]]]]:
        """
        Load master table from HDF5 file.
        
        Parameters:
        -----------
        detector_id : Any
            Detector ID to load
        df_index : pd.DataFrame, optional
            Index DataFrame to use for fixing defocus column. If None and fix_defocus=True,
            will load from default pickle file.
        fix_defocus : bool, default=True
            If True, automatically fix defocus column using correct mapping from df_index
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        tuple
            (master_table, per_obs_row_map, filenames, observation_index_info)
            - master_table: DataFrame with all columns including observation_index_info in attrs
            - per_obs_row_map: dict mapping lv1_filename to Series of source_id -> row_index
            - filenames: list of lv1_filenames used
            - observation_index_info: dict mapping test_id to list of (lv1_filename, observation_index)
        """
        suffix = '_ext' if self.extended else ''
        filename = f"master_table_detector_{detector_id}{suffix}.h5"
        filepath = os.path.join(self.base_path, filename)
        
        metadata_filename = f"master_table_detector_{detector_id}{suffix}_metadata.pkl"
        metadata_filepath = os.path.join(self.base_path, metadata_filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Master table not found: {filepath}")
        
        if not os.path.exists(metadata_filepath):
            raise FileNotFoundError(f"Metadata file not found: {metadata_filepath}")
        
        if verbose:
            print(f"Loading master table from {filepath}...")
        
        # Load master_table from HDF5
        master_table = pd.read_hdf(filepath, key='master_table')
        
        # Load metadata from pickle
        with open(metadata_filepath, 'rb') as f:
            metadata = pickle.load(f)
        
        per_obs_row_map = metadata['per_obs_row_map']
        filenames = metadata['filenames']
        observation_index_info = metadata['observation_index_info']
        
        # Restore observation_index_info to master_table.attrs
        master_table.attrs['observation_index_info'] = observation_index_info
        
        if verbose:
            print(f"Loaded master table: {master_table.shape[0]} sources")
            print(f"  Filter mag: {metadata.get('filter_mag_min', 'N/A')} - {metadata.get('filter_mag_max', 'N/A')}")
            print(f"  Crop size: {metadata.get('crop_size', 'N/A')}")
        
        # Fix defocus column if requested
        if fix_defocus and 'defocus' in master_table.columns:
            if df_index is None:
                # Load df_index from default pickle file
                from euclid_defocus.config import data_path
                df_index_path = os.path.join(data_path, 'Dataframes', f'{self.type_focus}_full.pkl')
                
                if os.path.exists(df_index_path):
                    if verbose:
                        print(f"\nFixing defocus column using {df_index_path}...")
                    with open(df_index_path, 'rb') as f:
                        df_index = pickle.load(f)
                    master_table = self.fix_defocus_column(master_table, df_index, verbose=verbose)
                else:
                    if verbose:
                        print(f"Warning: Could not find df_index at {df_index_path}, skipping defocus fix")
            else:
                if verbose:
                    print(f"\nFixing defocus column...")
                master_table = self.fix_defocus_column(master_table, df_index, verbose=verbose)
        
        return master_table, per_obs_row_map, filenames, observation_index_info
    
    @staticmethod
    def filter_conditions(
        master_table: pd.DataFrame,
        dict_conditions: Dict[str, Tuple[Optional[float], Optional[float]]],
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Filter master table based on a dictionary of conditions.
        
        Parameters:
        -----------
        master_table : pd.DataFrame
            Master table to filter
        dict_conditions : Dict[str, Tuple[Optional[float], Optional[float]]]
            Dictionary where keys are column names and values are tuples (min, max).
            Either min or max can be None to skip that bound.
            
            Special syntax for NaN filtering:
            - Use 'notna' as the tuple to remove all NaN values: {'teff': 'notna'}
            - Use ('notna', max_val) to remove NaN AND apply max filter
            - Use (min_val, 'notna') to remove NaN AND apply min filter
            
            Examples:
                {'phot_rp_mean_mag': (15, 16)}  # Range filter
                {'teff_closest': (5000, None)}  # Min only
                {'teff_gspphot': 'notna'}  # Remove NaN values
                {'bp_rp': ('notna', 2.0)}  # Remove NaN AND values > 2.0
        verbose : bool, default=False
            Print filtering information
            
        Returns:
        --------
        pd.DataFrame
            Filtered master table
        """
        filtered_table = master_table.copy()
        original_len = len(filtered_table)
        
        if verbose and dict_conditions:
            print(f"Applying {len(dict_conditions)} filter conditions...")
        
        for col_name, condition in dict_conditions.items():
            if col_name not in filtered_table.columns:
                if verbose:
                    print(f"  ⚠️  Column '{col_name}' not found, skipping filter")
                continue
            
            before_len = len(filtered_table)
            
            # Handle special 'notna' syntax
            if condition == 'notna':
                # Remove all NaN values
                filtered_table = filtered_table[filtered_table[col_name].notna()]
                
                after_len = len(filtered_table)
                if verbose:
                    removed = before_len - after_len
                    if removed > 0:
                        print(f"  ✓ {col_name} [not NaN]: removed {removed} rows ({removed/before_len*100:.1f}%)")
                continue
            
            # Unpack tuple condition
            if not isinstance(condition, tuple) or len(condition) != 2:
                if verbose:
                    print(f"  ⚠️  Invalid condition format for '{col_name}', skipping")
                continue
            
            min_val, max_val = condition
            
            # Check for 'notna' in tuple positions
            remove_nan = False
            if min_val == 'notna' or max_val == 'notna':
                remove_nan = True
                filtered_table = filtered_table[filtered_table[col_name].notna()]
                
                # Adjust min/max if 'notna' was used
                if min_val == 'notna':
                    min_val = None
                if max_val == 'notna':
                    max_val = None
            
            # Apply minimum filter
            if min_val is not None:
                filtered_table = filtered_table[filtered_table[col_name] >= min_val]
            
            # Apply maximum filter
            if max_val is not None:
                filtered_table = filtered_table[filtered_table[col_name] <= max_val]
            
            after_len = len(filtered_table)
            
            if verbose:
                removed = before_len - after_len
                if removed > 0:
                    # Build range string
                    parts = []
                    if remove_nan:
                        parts.append("not NaN")
                    if min_val is not None or max_val is not None:
                        range_str = f"[{min_val if min_val is not None else '-∞'}, {max_val if max_val is not None else '+∞'}]"
                        parts.append(range_str)
                    
                    filter_desc = " & ".join(parts) if parts else "filter"
                    print(f"  ✓ {col_name} {filter_desc}: removed {removed} rows ({removed/before_len*100:.1f}%)")
        
        if verbose:
            total_removed = original_len - len(filtered_table)
            print(f"Total: {original_len} → {len(filtered_table)} rows ({total_removed} removed, {total_removed/original_len*100:.1f}%)")
        
        return filtered_table
    
    def fix_defocus_column(
        self,
        master_table: pd.DataFrame,
        df_index: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Fix the defocus column in master_table by correctly mapping from df_index.
        
        This corrects tables where defocus was incorrectly set to detector IDs (nids_pos)
        instead of actual defocus values.
        
        Parameters:
        -----------
        master_table : pd.DataFrame
            Master table with 'test_id' column and potentially incorrect 'defocus' column
        df_index : pd.DataFrame
            Index DataFrame containing correct defocus values
        verbose : bool, default=True
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Master table with corrected defocus column
        """
        if 'test_id' not in master_table.columns:
            raise ValueError("master_table must have 'test_id' column")
        
        if 'test_id' not in df_index.columns or 'defocus' not in df_index.columns:
            raise ValueError("df_index must have 'test_id' and 'defocus' columns")
        
        # Create correct mapping from test_id to defocus
        defocus_map = df_index.groupby('test_id')['defocus'].first().to_dict()
        
        # Store old values if they exist (for comparison)
        if 'defocus' in master_table.columns and verbose:
            old_unique = sorted(master_table['defocus'].dropna().unique())
            print(f"Old defocus values: {old_unique}")
        
        # Apply correct defocus mapping
        master_table['defocus'] = master_table['test_id'].map(defocus_map)
        
        if verbose:
            new_unique = sorted(master_table['defocus'].dropna().unique())
            print(f"✓ Fixed defocus column")
            print(f"New defocus values: {new_unique}")
            print(f"Defocus range: [{master_table['defocus'].min():.1f}, {master_table['defocus'].max():.1f}] microns")
        
        return master_table

