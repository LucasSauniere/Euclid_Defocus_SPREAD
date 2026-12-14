from astroquery.gaia import Gaia
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
import numpy as np
import warnings
from typing import Optional, Union, List, Dict, Any
from astropy.table import Table

from .constants import DETECTOR_SCIENCE_SIZE, STELLAR_TEMPERATURES_MEAN

import logging
logging.getLogger('astroquery.utils.tap.core').setLevel(logging.WARNING)

cols_to_drop_for_psf = [
    # Identifiers / bookkeeping you likely don't need as features
    'solution_id', 'designation', 'random_index',

    # Derived totals unlikely to be used directly
    'pm',  # vector length of proper motion

    # Astrometric correlation coefficients (rarely used in PSF modeling)
    'ra_dec_corr','ra_parallax_corr','ra_pmra_corr','ra_pmdec_corr',
    'dec_parallax_corr','dec_pmra_corr','dec_pmdec_corr',
    'parallax_pmra_corr','parallax_pmdec_corr','pmra_pmdec_corr',

    # Detailed astrometric counts and flags beyond the key quality metrics
    'astrometric_n_obs_al','astrometric_n_obs_ac',
    'astrometric_n_good_obs_al','astrometric_n_bad_obs_al',
    'astrometric_params_solved','astrometric_primary_flag',

    # Chromatic proxy correlations (keep pseudocolour itself)
    'pseudocolour','pseudocolour_error','visibility_periods_used','astrometric_matched_transits',
    'ra_pseudocolour_corr','dec_pseudocolour_corr','parallax_pseudocolour_corr',
    'pmra_pseudocolour_corr','pmdec_pseudocolour_corr',
    'parallax','parallax_error','parallax_over_error',

    # Transit bookkeeping (keep visibility_periods_used, astrometric_matched_transits)
    'matched_transits','new_matched_transits','matched_transits_removed',

    # Scan-direction diagnostics (useful for survey analysis, not for per-star PSF features)
    'scan_direction_strength_k1','scan_direction_strength_k2',
    'scan_direction_strength_k3','scan_direction_strength_k4',
    'scan_direction_mean_k1','scan_direction_mean_k2',
    'scan_direction_mean_k3','scan_direction_mean_k4',

    # Photometry counts and less-informative flux stats (keep core flux/mag)
    'phot_g_n_obs',
    'phot_bp_n_obs','phot_bp_mean_flux_error','phot_bp_mean_flux_over_error',
    'phot_rp_n_obs','phot_rp_mean_flux_error','phot_rp_mean_flux_over_error',

    # BP/RP contamination/blend counts (optional; drop if not used)
    'phot_bp_n_contaminated_transits','phot_bp_n_blended_transits',
    'phot_rp_n_contaminated_transits','phot_rp_n_blended_transits',

    # Processing modes/flags
    'phot_proc_mode',

    # Radial velocity domain (not relevant to PSF)
    'radial_velocity','radial_velocity_error','rv_method_used',
    'rv_nb_transits','rv_nb_deblended_transits','rv_visibility_periods_used',
    'rv_expected_sig_to_noise','rv_renormalised_gof','rv_chisq_pvalue',
    'rv_time_duration','rv_amplitude_robust','rv_template_teff',
    'rv_template_logg','rv_template_fe_h','rv_atm_param_origin',
    'vbroad','vbroad_error','vbroad_nb_transits',
    'grvs_mag','grvs_mag_error','grvs_mag_nb_transits','rvs_spec_sig_to_noise',

    # Variability/classification flags (drop if you filter elsewhere)
    'phot_variable_flag','in_qso_candidates','in_galaxy_candidates',
    'non_single_star','has_xp_continuous','has_xp_sampled','has_rvs',
    'has_epoch_photometry','has_epoch_rv','has_mcmc_gspphot','has_mcmc_msc',
    'in_andromeda_survey',
    'classprob_dsc_combmod_quasar','classprob_dsc_combmod_galaxy',

    # Sky coordinates in other frames (keep ra/dec; drop these if unused)
    'l','b','ecl_lon','ecl_lat',

    # GSP-Phot detailed posteriors (keep central values only, drop bounds unless you use them)
    'teff_gspphot_lower','teff_gspphot_upper',
    'logg_gspphot_lower','logg_gspphot_upper',
    'mh_gspphot_lower','mh_gspphot_upper',
    'distance_gspphot','distance_gspphot_lower','distance_gspphot_upper',
    'azero_gspphot','azero_gspphot_lower','azero_gspphot_upper',
    'ag_gspphot','ag_gspphot_lower','ag_gspphot_upper',
    'ebpminrp_gspphot','ebpminrp_gspphot_lower','ebpminrp_gspphot_upper',
    'libname_gspphot',

    # Convenience or redundant corrected coordinates (keep ra_corrected/dec_corrected)
    # If you only use corrected detector coords, you can drop x_orig/y_orig;
    # otherwise keep them and drop these two lines.
    # 'x_orig','y_orig',
]

def find_closest_temp(gaia_table):
    closest_temps = []
    for temp in gaia_table['teff_gspphot']:
        idx = (np.abs(STELLAR_TEMPERATURES_MEAN - temp)).argmin()
        closest_temps.append(STELLAR_TEMPERATURES_MEAN[idx])
    gaia_table['teff_closest'] = closest_temps
    return gaia_table

class EuclidGaiaQuery:
    """
    A specialized Gaia query class for Euclid telescope data with proper motion
    correction and stellar classification capabilities.
    """

    def __init__(self, verbose: bool = False):
        self.detector_size_pix = DETECTOR_SCIENCE_SIZE  # Size of Euclid detectors in pixels
        self.gaia_epoch = Time('2016-01-01T00:00:00')  # Gaia reference epoch (J2016.0)
        self.verbose = verbose
        
        # Default columns for Euclid analysis
        self.default_columns = [
            'source_id', 'ra', 'dec', 'pmra', 'pmdec', 'parallax',
            'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
            'ruwe', 'phot_g_mean_flux_over_error', 'classprob_dsc_combmod_star',
            'non_single_star'
        ]
        
        # Configure Gaia settings
        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        Gaia.ROW_LIMIT = -1
        
        # Import erfa warnings to suppress them when needed
        try:
            from erfa import ErfaWarning
            warnings.ErfaWarning = ErfaWarning
        except ImportError:
            pass
        
        if self.verbose:
            print(f"EuclidGaiaQuery initialized with:")
            print(f"  - Detector size: {self.detector_size_pix}x{self.detector_size_pix} pixels")
            print(f"  - Gaia reference epoch: {self.gaia_epoch.iso}")
            # print(f"  - Default columns ({len(self.default_columns)}): {', '.join(self.default_columns)}")
            print(f"  - Gaia table: {Gaia.MAIN_GAIA_TABLE}")
            print(f"  - Verbose mode: ON")
    
    def query_image_field(self, lv1_filename: str, lv1_path: str, type_focus: str = "focus", 
                         star_prob_threshold: float = 0.5, 
                         apply_proper_motion: bool = True,
                         additional_filters: Optional[Dict] = None,
                         custom_columns: Optional[List[str]] = None,
                         use_all_columns: bool = True,
                         filter_binaries: bool = True,
                         extract_crops: bool = False,
                         crop_size: int = 16,
                         filter_out_of_bounds_crops: bool = True,
                         filter_close_sources: bool = True,
                         search_method: str = "rectangular",
                         bad_pixel_filtering: bool = True,
                         bad_pixel_strategy: str = "filter",
                         hot_pixel_threshold: float = 3.0,
                         correction_box_size: int = 3,
                         min_distance_from_center: float = 0.0,
                         background_subtraction : bool = False,
                         add_closest_temp: bool = True
                         ) -> Table:
        """
        Query Gaia sources for a specific Euclid image field with proper motion correction.
        
        Parameters:
        -----------
        lv1_filename : str
            Filename of the Euclid image (contains observation date)
        lv1_path : str
            Path to the image data
        type_focus : str
            Focus type ("focus" or "finefocus")
        star_prob_threshold : float
            Minimum stellar probability threshold (default: 0.5)
        apply_proper_motion : bool
            Whether to apply proper motion correction (default: True)
        additional_filters : dict, optional
            Additional filtering parameters
        custom_columns : list, optional
            Custom list of columns to retrieve (overrides default_columns)
        use_all_columns : bool
            If True, retrieve all available columns (ignores default_columns and custom_columns)
        filter_binaries : bool
            If True, remove binary/multiple star systems (non_single_star != 0)
        extract_crops : bool
            If True, extract star crops from the image (default: False)
        crop_size : int
            Size of the square crops to extract in pixels (default: 16)
        filter_out_of_bounds_crops : bool
            If True, filter out sources where the crop would extend outside the image
            boundaries after proper motion correction (default: False)
        filter_close_sources : bool
            If True, filter out sources that are too close to each other based on crop size
            and pixel scale (default: False)
        search_method : str
            Search method to use: "rectangular" (default) for rectangular field search,
            or "circular" for circular cone search
        bad_pixel_filtering : bool
            If True, apply bad/hot pixel filtering to extracted star crops (default: True)
        bad_pixel_strategy : str
            Strategy for handling bad pixels: "filter" (default) to remove sources with 
            bad pixels, or "correct" to fix bad pixels in place
        hot_pixel_threshold : float
            Threshold multiplier for hot pixel detection. A pixel is considered hot
            if it's greater than hot_pixel_threshold * median(crop) (default: 3.0)
        correction_box_size : int
            Size of the box around each pixel for median calculation in bad pixel
            correction (default: 3)
        min_distance_from_center : float
            Minimum distance from crop center (in pixels) to correct hot pixels.
            Pixels closer to center than this distance will not be corrected to
            preserve the star signal (default: 6.0)
            
        Returns:
        --------
        astropy.table.Table
            Gaia catalog with corrected positions and pixel coordinates
        """
        # Log query parameters if verbose
        if self.verbose:
            print(f"\n=== EuclidGaiaQuery Parameters ===")
            print(f"File: {lv1_filename}")
            print(f"Focus type: {type_focus}")
            print(f"Stellar probability threshold: {star_prob_threshold}")
            print(f"Apply proper motion correction: {apply_proper_motion}")
            print(f"Filter binaries: {filter_binaries}")
            print(f"Extract star crops: {extract_crops}")
            if extract_crops:
                print(f"Crop size: {crop_size}x{crop_size} pixels")
                print(f"Bad pixel filtering: {bad_pixel_filtering}")
                if bad_pixel_filtering:
                    print(f"Bad pixel strategy: {bad_pixel_strategy}")
                    print(f"Hot pixel threshold: {hot_pixel_threshold}")
                    if bad_pixel_strategy == "correct":
                        print(f"Correction box size: {correction_box_size}")
                        print(f"Min distance from center: {min_distance_from_center}")
            print(f"Filter out-of-bounds crops: {filter_out_of_bounds_crops}")
            print(f"Filter close sources: {filter_close_sources}")
            print(f"Search method: {search_method}")
            print(f"Additional filters: {additional_filters}")
            print(f"Use all columns: {use_all_columns}")
            if custom_columns:
                print(f"Custom columns ({len(custom_columns)}): {', '.join(custom_columns)}")
            elif not use_all_columns:
                print(f"Using default columns ({len(self.default_columns)}): {', '.join(self.default_columns)}")
            print("=" * 35)
        
        # Import required modules
        from euclid_defocus.wcs_tools import get_wcs_from_file
        from euclid_defocus.general_tools import get_data
        
        # Get WCS and image data
        wcs = get_wcs_from_file(lv1_filename, type_focus)
        
        # Calculate search parameters based on method
        if search_method == "rectangular":
            ra_min, ra_max, dec_min, dec_max = self._calculate_rectangular_search_parameters(wcs)
            # Query Gaia catalog with rectangular search
            gaia_table = self._query_gaia_catalog_rectangular(ra_min, ra_max, dec_min, dec_max,
            star_prob_threshold, additional_filters,
            custom_columns, use_all_columns, filter_binaries)
        else:  # circular
            img_center_coords, search_radius_deg = self._calculate_search_parameters(wcs)
            # Query Gaia catalog with circular search
            gaia_table = self._query_gaia_catalog(img_center_coords, search_radius_deg, 
            star_prob_threshold, additional_filters,
            custom_columns, use_all_columns, filter_binaries)
        
        if len(gaia_table) == 0:
            print("No sources found in the field")
            return gaia_table
            
        # Apply proper motion correction if requested
        if apply_proper_motion:
            obs_time = self._extract_observation_time(lv1_filename)
            gaia_table = self._apply_proper_motion_correction(gaia_table, obs_time, wcs)
        else:
            # Still add pixel coordinates for original positions
            gaia_table = self._add_pixel_coordinates(gaia_table, wcs)

        # Filter out sources where crops would extend outside image boundaries
        if filter_out_of_bounds_crops:
            gaia_table = self._filter_out_of_bounds_crops(gaia_table, crop_size)
        
        # Filter out sources that are too close to each other
        if filter_close_sources:
            gaia_table = self._filter_close_sources_by_crop_size(gaia_table, wcs, crop_size)
        
        # Extract star crops if requested
        if extract_crops:
            img = get_data(lv1_path)
            gaia_table = self._extract_star_crops(gaia_table, img, crop_size, 
                                                 bad_pixel_filtering, bad_pixel_strategy,
                                                 hot_pixel_threshold, correction_box_size, 
                                                 min_distance_from_center, background_subtraction)

        # Add closest temperature information if requested
        if add_closest_temp:
            gaia_table = find_closest_temp(gaia_table)

        # Drop the unnecessary columns from the Gaia table
        gaia_table.remove_columns(cols_to_drop_for_psf)

        if self.verbose:
            print(f"\n======= Finalization ======")
        print(f"Final number of sources in Gaia table: {len(gaia_table)}")

        return gaia_table
    
    # def _extract_star_crops(self, gaia_table: Table, img: np.ndarray, crop_size: int, 
    #                        bad_pixel_filtering: bool = True, bad_pixel_strategy: str = "filter",
    #                        hot_pixel_threshold: float = 3.0, correction_box_size: int = 3, 
    #                        min_distance_from_center: float = 6.0) -> Table:
    #     """Extract square image crops around each star position with optional bad pixel filtering/correction."""
    #     half_size = crop_size // 2
    #     crops = []
    #     valid_sources_mask = []
    #     total_corrected_pixels = 0
    #     sources_filtered_out = 0
        
    #     for i, row in enumerate(gaia_table):
    #         x = int(np.round(row['x_corrected'])) if 'x_corrected' in row.colnames else int(np.round(row['x_orig']))
    #         y = int(np.round(row['y_corrected'])) if 'y_corrected' in row.colnames else int(np.round(row['y_orig']))
            
    #         # Define crop boundaries
    #         x_min = max(x - half_size, 0)
    #         x_max = min(x + half_size, img.shape[1])
    #         y_min = max(y - half_size, 0)
    #         y_max = min(y + half_size, img.shape[0])
            
    #         # Extract crop
    #         crop = img[y_min:y_max, x_min:x_max]
            
    #         # Handle bad pixel filtering/correction
    #         if bad_pixel_filtering:
    #             has_bad_pixels = self._detect_bad_pixels_in_crop(crop, hot_pixel_threshold, min_distance_from_center)
                
    #             if bad_pixel_strategy == "filter" and has_bad_pixels:
    #                 # Filter out this source - don't add it to crops
    #                 valid_sources_mask.append(False)
    #                 sources_filtered_out += 1
    #                 # if self.verbose:
    #                 #     print(f"Source {i} filtered out due to bad pixels")
    #                 continue  # Skip to next source
    #             elif bad_pixel_strategy == "correct" and has_bad_pixels:
    #                 # Correct bad pixels in the crop
    #                 original_crop = crop.copy()
    #                 crop = self._correct_bad_pixels(crop, hot_pixel_threshold, 
    #                                               correction_box_size, min_distance_from_center)
    #                 # Count corrected pixels for verbose output
    #                 if self.verbose:
    #                     n_corrected = np.sum(original_crop != crop)
    #                     total_corrected_pixels += n_corrected
            
    #         crops.append(crop)
    #         valid_sources_mask.append(True)
        
    #     # Filter the gaia_table to only include sources with valid crops
    #     if bad_pixel_filtering and bad_pixel_strategy == "filter":
    #         valid_sources_mask = np.array(valid_sources_mask)
    #         gaia_table = gaia_table[valid_sources_mask]
        
    #     gaia_table['star_crops'] = crops
        
    #     if self.verbose:
    #         processing_msg = ""
    #         if bad_pixel_filtering:
    #             if bad_pixel_strategy == "filter":
    #                 processing_msg = f" (filtered out {sources_filtered_out} sources with bad pixels)"
    #             elif bad_pixel_strategy == "correct":
    #                 processing_msg = f" (corrected bad pixels: {total_corrected_pixels} pixels corrected)"
    #         print(f"Extracted star crops of size {crop_size}x{crop_size} pixels for {len(gaia_table)} sources{processing_msg}")
        
    #     return gaia_table

    def _extract_star_crops(
        self,
        gaia_table: Table,
        img: np.ndarray,
        crop_size: int,
        bad_pixel_filtering: bool = True,
        bad_pixel_strategy: str = "filter",
        hot_pixel_threshold: float = 3.0,
        correction_box_size: int = 3,
        min_distance_from_center: float = 6.0,
        background_subtraction: bool = True,
    ) -> Table:
        """
        Extract square image crops around each star position with optional bad pixel filtering/correction
        and optional background subtraction.
        """
        half_size = crop_size // 2
        crops = []
        valid_sources_mask = []
        total_corrected_pixels = 0
        sources_filtered_out = 0

        # Optional: Estimate global background (e.g. with SExtractorBackground)
        if background_subtraction:
            from photutils.background import Background2D, SExtractorBackground
            from astropy.stats import SigmaClip

            sigma_clip = SigmaClip(sigma=3.0, maxiters=10)
            bkg_estimator = SExtractorBackground()
            bkg = Background2D(
                img,
                box_size=(128, 128),
                filter_size=(5, 5),
                sigma_clip=sigma_clip,
                bkg_estimator=bkg_estimator,
                exclude_percentile=90.0,
            )
            img = img - bkg.background  # Subtract large-scale background

            if self.verbose:
                print(f"Background subtraction applied using SExtractorBackground.")

        for i, row in enumerate(gaia_table):
            x = int(np.round(row["x_corrected"])) if "x_corrected" in row.colnames else int(np.round(row["x_orig"]))
            y = int(np.round(row["y_corrected"])) if "y_corrected" in row.colnames else int(np.round(row["y_orig"]))

            # Define crop boundaries
            x_min = max(x - half_size, 0)
            x_max = min(x + half_size, img.shape[1])
            y_min = max(y - half_size, 0)
            y_max = min(y + half_size, img.shape[0])

            # Extract crop
            crop = img[y_min:y_max, x_min:x_max]

            # Handle bad pixel filtering/correction
            if bad_pixel_filtering:
                has_bad_pixels = self._detect_bad_pixels_in_crop(crop, hot_pixel_threshold, min_distance_from_center)

                if bad_pixel_strategy == "filter" and has_bad_pixels:
                    valid_sources_mask.append(False)
                    sources_filtered_out += 1
                    continue
                elif bad_pixel_strategy == "correct" and has_bad_pixels:
                    original_crop = crop.copy()
                    crop = self._correct_bad_pixels(
                        crop, hot_pixel_threshold, correction_box_size, min_distance_from_center
                    )
                    if self.verbose:
                        n_corrected = np.sum(original_crop != crop)
                        total_corrected_pixels += n_corrected

            crops.append(crop)
            valid_sources_mask.append(True)

        # Filter table if sources were removed
        if bad_pixel_filtering and bad_pixel_strategy == "filter":
            valid_sources_mask = np.array(valid_sources_mask)
            gaia_table = gaia_table[valid_sources_mask]

        gaia_table["star_crops"] = crops

        if self.verbose:
            msg = f"Extracted star crops ({crop_size}×{crop_size}) for {len(gaia_table)} sources"
            if bad_pixel_filtering:
                if bad_pixel_strategy == "filter":
                    msg += f" (filtered out {sources_filtered_out} bad sources)"
                else:
                    msg += f" (corrected {total_corrected_pixels} pixels)"
            if background_subtraction:
                msg += " with background subtraction."
            print(msg)

        return gaia_table
    
    def _filter_out_of_bounds_crops(self, gaia_table: Table, crop_size: int) -> Table:
        """
        Filter out sources where the crop would go out of image bounds.
        
        Parameters:
        -----------
        gaia_table : Table
            Table with star positions (must have x_corrected and y_corrected columns)
        crop_size : int
            Size of the square crop in pixels
            
        Returns:
        --------
        Table
            Filtered table with sources that have valid crop boundaries
        """
        if len(gaia_table) == 0:
            return gaia_table
            
        half_size = crop_size // 2
        img_height, img_width = self.detector_size_pix, self.detector_size_pix
        
        # Use corrected positions if available, otherwise use original positions
        x_col = 'x_corrected' if 'x_corrected' in gaia_table.colnames else 'x_orig'
        y_col = 'y_corrected' if 'y_corrected' in gaia_table.colnames else 'y_orig'
        
        # Calculate crop boundaries for all sources
        x_centers = np.array(gaia_table[x_col])
        y_centers = np.array(gaia_table[y_col])
        
        # Check if crop boundaries would be within image bounds
        x_min_bounds = x_centers - half_size
        x_max_bounds = x_centers + half_size
        y_min_bounds = y_centers - half_size
        y_max_bounds = y_centers + half_size
        
        # Create mask for sources with valid crop boundaries
        valid_mask = (
            (x_min_bounds >= 0) & 
            (x_max_bounds < img_width) & 
            (y_min_bounds >= 0) & 
            (y_max_bounds < img_height)
        )
        
        # Filter the table
        filtered_table = gaia_table[valid_mask]
        
        if self.verbose:
            n_filtered_out = len(gaia_table) - len(filtered_table)
            print(f"Filtered out {n_filtered_out} sources with out-of-bounds crops ({n_filtered_out/len(gaia_table)*100:.1f}%)")
            print(f"Remaining sources with valid {crop_size}x{crop_size} crops: {len(filtered_table)}")
        
        return filtered_table

    def _filter_close_sources_by_crop_size(self, gaia_table: Table, wcs, crop_size: int) -> Table:
        """
        Filter out sources that are too close to each other based on crop size and pixel scale.
        
        Parameters:
        -----------
        gaia_table : Table
            Table with star positions (must have ra_corrected and dec_corrected columns)
        wcs : astropy.wcs.WCS
            WCS transformation object
        crop_size : int
            Size of the square crop in pixels
            
        Returns:
        --------
        Table
            Filtered table with sources that are not too close to each other
        """
        if len(gaia_table) == 0:
            return gaia_table
            
        # Use corrected coordinates if available, otherwise use original coordinates
        if 'ra_corrected' in gaia_table.colnames and 'dec_corrected' in gaia_table.colnames:
            ra_col = 'ra_corrected'
            dec_col = 'dec_corrected'
        else:
            ra_col = 'ra'
            dec_col = 'dec'
        
        # Step 1: Get pixel scale from WCS
        pixel_scales = wcs.proj_plane_pixel_scales()
        pixel_scale_arcsec = np.mean([pixel_scales[0].to(u.arcsec).value, 
                                     pixel_scales[1].to(u.arcsec).value])
        
        # Step 2: Convert to SkyCoord
        coords = SkyCoord(ra=gaia_table[ra_col], dec=gaia_table[dec_col], unit=(u.deg, u.deg))
        
        # Step 3: Compute pairwise separations
        separations = coords[:, None].separation(coords[None, :])
        
        # Step 4: Calculate threshold based on crop size and pixel scale
        # threshold = √2 * (crop_size/2) * pixel_scale_arcsec
        threshold = np.sqrt(2) * (crop_size // 2) * pixel_scale_arcsec * u.arcsec
        
        n_stars = len(coords)
        
        # Create mask for stars to remove (keep only isolated stars)
        mask_to_remove = np.zeros(n_stars, dtype=bool)
        
        for i in range(n_stars):
            # Check if this star has any neighbor closer than threshold (excluding itself)
            close_neighbors = (separations[i] < threshold) & (separations[i] > 0*u.arcsec)
            if np.any(close_neighbors):
                mask_to_remove[i] = True
        
        if self.verbose:
            print(f"Close source filtering with crop size {crop_size}px:")
            print(f"  Pixel scale: {pixel_scale_arcsec:.4f} arcsec/pixel")
            print(f"  Threshold: {threshold.to(u.arcsec).value:.2f} arcsec")
            print(f"  Stars before filtering: {len(gaia_table)}")
            print(f"  Stars to remove (too close to others): {np.sum(mask_to_remove)}")
        
        # Step 5: Filter results (keep stars that are NOT too close to others)
        filtered_table = gaia_table[~mask_to_remove]
        
        if self.verbose:
            print(f"  Stars after filtering: {len(filtered_table)} ({len(filtered_table)/len(gaia_table)*100:.1f}% remaining)")
        
        return filtered_table

    def _calculate_search_parameters(self, wcs):
        """Calculate image center coordinates and search radius."""
        img_width, img_height = self.detector_size_pix, self.detector_size_pix
        img_center_x = img_width / 2
        img_center_y = img_height / 2
        
        # Convert image center to world coordinates
        img_center_skycoord = wcs.pixel_to_world(img_center_x, img_center_y)
        
        # Calculate search radius
        img_size = self.detector_size_pix
        radius_pixels = np.sqrt(2) * img_size / 2
        
        # Get pixel scale
        pixel_scales = wcs.proj_plane_pixel_scales()
        pixel_scale_deg = np.mean([pixel_scales[0].to(u.deg).value, 
                                  pixel_scales[1].to(u.deg).value])
        search_radius_deg = radius_pixels * pixel_scale_deg
        
        if self.verbose:
            print(f"Image dimensions: {img_width}x{img_height} pixels")
            print(f"Image center: ({img_center_x:.1f}, {img_center_y:.1f}) pixels")
            print(f"Pixel scale: {pixel_scale_deg*3600:.4f} arcsec/pixel")
            print(f"Search radius: {radius_pixels:.1f} pixels = {search_radius_deg:.4f}° = {search_radius_deg*3600:.1f} arcsec")
        
            print(f"Image center: RA={img_center_skycoord.ra.deg:.6f}°, "
                f"Dec={img_center_skycoord.dec.deg:.6f}°")
            print(f"Search radius: {search_radius_deg:.4f}° ({search_radius_deg*3600:.1f} arcsec)")
            
        return img_center_skycoord, search_radius_deg
    
    def _calculate_rectangular_search_parameters(self, wcs):
        """Calculate actual min/max RA/Dec bounds from image corners to handle rotated WCS."""
        img_height, img_width = self.detector_size_pix, self.detector_size_pix
        
        # Get image corners in pixel coordinates
        corners_pix = np.array([
            [0, 0],                          # bottom-left
            [img_width-1, 0],                # bottom-right  
            [img_width-1, img_height-1],     # top-right
            [0, img_height-1]                # top-left
        ])
        
        # Convert pixel corners to sky coordinates
        corners_sky = wcs.pixel_to_world(corners_pix[:, 0], corners_pix[:, 1])
        corners_ra = [coord.ra.degree for coord in corners_sky]
        corners_dec = [coord.dec.degree for coord in corners_sky]
        
        # Calculate actual image bounds in sky coordinates
        ra_min, ra_max = min(corners_ra), max(corners_ra)
        dec_min, dec_max = min(corners_dec), max(corners_dec)
        
        # Calculate center and dimensions for backward compatibility
        img_center_x = img_width / 2
        img_center_y = img_height / 2
        img_center_skycoord = wcs.pixel_to_world(img_center_x, img_center_y)
        
        # Calculate actual spans (handles rotation properly)
        width_deg = ra_max - ra_min
        height_deg = dec_max - dec_min
        
        if self.verbose:
            print(f"Image dimensions: {img_width}x{img_height} pixels")
            print(f"Image center: ({img_center_x:.1f}, {img_center_y:.1f}) pixels")
            print(f"Image center: RA={img_center_skycoord.ra.deg:.6f}°, Dec={img_center_skycoord.dec.deg:.6f}°")
            print(f"Actual image bounds:")
            print(f"  RA: {ra_min:.6f}° to {ra_max:.6f}° (span: {width_deg:.6f}°)")
            print(f"  Dec: {dec_min:.6f}° to {dec_max:.6f}° (span: {height_deg:.6f}°)")
            print(f"Search area: {width_deg:.4f}° x {height_deg:.4f}° ({width_deg*3600:.1f}\" x {height_deg*3600:.1f}\")")
        
        # Return actual bounds instead of center + half-widths
        return ra_min, ra_max, dec_min, dec_max
    
    def _query_gaia_catalog_rectangular(self, ra_min, ra_max, dec_min, dec_max, star_prob_threshold, 
                                       additional_filters, custom_columns, use_all_columns, filter_binaries):
        """Query Gaia catalog using rectangular search with actual min/max bounds."""
        try:
            # Calculate center coordinates for query_object_async (if needed for use_all_columns)
            ra_center = (ra_min + ra_max) / 2
            dec_center = (dec_min + dec_max) / 2
            width_deg = ra_max - ra_min
            height_deg = dec_max - dec_min
            
            from astropy.coordinates import SkyCoord
            center_coords = SkyCoord(ra=ra_center*u.deg, dec=dec_center*u.deg, frame='icrs')
            
            # Determine which columns to retrieve
            if use_all_columns:
                if self.verbose:
                    print("Querying with ALL available columns using rectangular search")
                # Use query_object_async with rectangular search
                gaia_table = Gaia.query_object_async(
                    coordinate=center_coords,
                    width=u.Quantity(width_deg, u.deg),
                    height=u.Quantity(height_deg, u.deg)
                )
            else:
                # Use specific columns with ADQL query for rectangular search
                columns_to_use = custom_columns if custom_columns else self.default_columns
                if self.verbose:
                    print(f"Querying with {len(columns_to_use)} columns using rectangular search: {', '.join(columns_to_use)}")
                
                # Build ADQL query with actual min/max bounds (handles rotation properly)
                columns_str = ", ".join(columns_to_use)
                
                query = f"""
                SELECT {columns_str}
                FROM gaiadr3.gaia_source
                WHERE ra BETWEEN {ra_min} AND {ra_max}
                  AND dec BETWEEN {dec_min} AND {dec_max}
                """
                
                if self.verbose:
                    print(f"ADQL Query bounds: RA [{ra_min:.6f}, {ra_max:.6f}], Dec [{dec_min:.6f}, {dec_max:.6f}]")
                    print(f"ADQL Query:\n{query.strip()}")
                
                job = Gaia.launch_job_async(query)
                gaia_table = job.get_results()
            
            print(f"Initial rectangular query returned {len(gaia_table)} sources")
            
            # Apply stellar probability filter
            if 'classprob_dsc_combmod_star' in gaia_table.colnames:
                stellar_mask = gaia_table['classprob_dsc_combmod_star'] >= star_prob_threshold
                gaia_table = gaia_table[stellar_mask]
                print(f"After stellar probability filter (≥{star_prob_threshold}): {len(gaia_table)} sources")
            else:
                if star_prob_threshold > 0:
                    print("Warning: classprob_dsc_combmod_star not available in this query - stellar filtering skipped")
            
            # Apply additional filters if provided
            if additional_filters or filter_binaries:
                gaia_table = self._apply_additional_filters(gaia_table, additional_filters, filter_binaries)
            
            # Pre-filter sources with valid proper motion data if proper motion correction will be applied
            # This helps reduce ERFA warnings
            if 'pmra' in gaia_table.colnames and 'pmdec' in gaia_table.colnames:
                before_pm_filter = len(gaia_table)
                valid_pm_mask = (np.isfinite(gaia_table['pmra']) & np.isfinite(gaia_table['pmdec']))
                sources_with_pm = np.sum(valid_pm_mask)
                sources_without_pm = before_pm_filter - sources_with_pm
                
                if self.verbose and sources_without_pm > 0:
                    print(f"Sources with valid proper motions: {sources_with_pm}")
                    print(f"Sources without proper motions: {sources_without_pm} (will use zero motion)")
            
            if self.verbose:
                print(f"Final rectangular query result: {len(gaia_table)} sources with {len(gaia_table.colnames)} columns")
                print(f"Available columns: {', '.join(gaia_table.colnames)}")
            
            return gaia_table
            
        except Exception as e:
            print(f"Error querying Gaia catalog with rectangular search: {e}")
            return Table()
    
    def _query_gaia_catalog(self, center_coords, radius_deg, star_prob_threshold, additional_filters,
                           custom_columns, use_all_columns, filter_binaries):
        """Query Gaia catalog with stellar probability filtering and column selection."""
        try:
            # Determine which columns to retrieve
            if use_all_columns:
                if self.verbose:
                    print("Querying with ALL available columns")
                # Use cone search without specifying columns (gets all)
                gaia_table = Gaia.cone_search_async(
                    coordinate=center_coords,
                    radius=u.Quantity(radius_deg, u.deg)
                ).get_results()
            else:
                # Use specific columns
                columns_to_use = custom_columns if custom_columns else self.default_columns
                if self.verbose:
                    print(f"Querying with {len(columns_to_use)} columns: {', '.join(columns_to_use)}")
                
                # Build ADQL query with specific columns
                ra_center = center_coords.ra.deg
                dec_center = center_coords.dec.deg
                columns_str = ", ".join(columns_to_use)
                
                query = f"""
                SELECT {columns_str}
                FROM gaiadr3.gaia_source
                WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_center}, {dec_center}, {radius_deg})) = 1
                """
                
                if self.verbose:
                    print(f"ADQL Query:\n{query.strip()}")
                
                job = Gaia.launch_job_async(query)
                gaia_table = job.get_results()
            
            print(f"Initial query returned {len(gaia_table)} sources")
            
            # Apply stellar probability filter
            if 'classprob_dsc_combmod_star' in gaia_table.colnames:
                stellar_mask = gaia_table['classprob_dsc_combmod_star'] >= star_prob_threshold
                gaia_table = gaia_table[stellar_mask]
                if self.verbose : 
                    print(f"After stellar probability filter (≥{star_prob_threshold}): {len(gaia_table)} sources")
            else:
                if star_prob_threshold > 0:
                    if self.verbose : 
                        print("Warning: classprob_dsc_combmod_star not available in this query - stellar filtering skipped")
            
            # Apply additional filters if provided
            if additional_filters or filter_binaries:
                gaia_table = self._apply_additional_filters(gaia_table, additional_filters, filter_binaries)
            
            # Pre-filter sources with valid proper motion data if proper motion correction will be applied
            # This helps reduce ERFA warnings
            if 'pmra' in gaia_table.colnames and 'pmdec' in gaia_table.colnames:
                before_pm_filter = len(gaia_table)
                valid_pm_mask = (np.isfinite(gaia_table['pmra']) & np.isfinite(gaia_table['pmdec']))
                sources_with_pm = np.sum(valid_pm_mask)
                sources_without_pm = before_pm_filter - sources_with_pm
                
                if self.verbose and sources_without_pm > 0:
                    print(f"Sources with valid proper motions: {sources_with_pm}")
                    print(f"Sources without proper motions: {sources_without_pm} (will use zero motion)")
            
            if self.verbose:
                print(f"Final query result: {len(gaia_table)} sources with {len(gaia_table.colnames)} columns")
                print(f"Available columns: {', '.join(gaia_table.colnames)}")
            
            return gaia_table
            
        except Exception as e:
            print(f"Error querying Gaia catalog: {e}")
            return Table()
    
    def _apply_additional_filters(self, gaia_table, filters, filter_binaries=True):
        """Apply additional filtering criteria."""
        original_count = len(gaia_table)
        
        # Default filter: Remove binary/multiple star systems (if enabled)
        if filter_binaries and 'non_single_star' in gaia_table.colnames:
            before_binary_filter = len(gaia_table)
            # Keep only single stars (non_single_star == 0)
            single_star_mask = gaia_table['non_single_star'] == 0
            gaia_table = gaia_table[single_star_mask]
            if self.verbose:
                print(f"Binary filter: {before_binary_filter} → {len(gaia_table)} sources (removed {before_binary_filter - len(gaia_table)} binary/multiple stars)")
        elif filter_binaries and self.verbose:
            print("Note: non_single_star column not available - binary filtering skipped")
        elif not filter_binaries and self.verbose:
            print("Binary filtering disabled")
        
        if filters:
            if self.verbose:
                print(f"Applying additional filters: {list(filters.keys())}")
            
            for filter_name, filter_value in filters.items():
                if filter_name == 'g_mag_range' and isinstance(filter_value, tuple):
                    if 'phot_g_mean_mag' in gaia_table.colnames:
                        mask = ((gaia_table['phot_g_mean_mag'] >= filter_value[0]) & 
                               (gaia_table['phot_g_mean_mag'] <= filter_value[1]))
                        before_count = len(gaia_table)
                        gaia_table = gaia_table[mask] 
                        if self.verbose:
                            print(f"  - G magnitude filter [{filter_value[0]}, {filter_value[1]}]: "
                                  f"{before_count} → {len(gaia_table)} sources")
                    else:
                        print(f"Warning: phot_g_mean_mag not available for magnitude filtering")
                    
                elif filter_name == 'ruwe_max':
                    if 'ruwe' in gaia_table.colnames:
                        mask = gaia_table['ruwe'] <= filter_value
                        before_count = len(gaia_table)
                        gaia_table = gaia_table[mask]
                        if self.verbose:
                            print(f"  - RUWE filter (≤{filter_value}): {before_count} → {len(gaia_table)} sources")
                    else:
                        print(f"Warning: ruwe not available for RUWE filtering")
                    
                elif filter_name == 'parallax_over_error_min':
                    if 'parallax' in gaia_table.colnames and 'parallax_error' in gaia_table.colnames:
                        mask = (gaia_table['parallax'] / gaia_table['parallax_error']) >= filter_value
                        before_count = len(gaia_table)
                        gaia_table = gaia_table[mask]
                        if self.verbose:
                            print(f"  - Parallax/error filter (≥{filter_value}): {before_count} → {len(gaia_table)} sources")
                    else:
                        print(f"Warning: parallax or parallax_error not available for parallax filtering")
        
        if self.verbose : 
            print(f"After additional filtering: {len(gaia_table)} sources (removed {original_count - len(gaia_table)})")
        return gaia_table
    
    def _extract_observation_time(self, lv1_filename):
        """Extract observation date from Euclid filename."""
        # Parse observation date from filename: A_20230723_051100_E_00000900_000001_wcs.fits
        obs_date_str = lv1_filename.split('_')[1]  # Extract '20230723'
        obs_date = Time(f"{obs_date_str[:4]}-{obs_date_str[4:6]}-{obs_date_str[6:8]}")
        
        dt_years = (obs_date - self.gaia_epoch).to_value('year')
        if self.verbose : 
            print(f"Observation date: {obs_date.iso}")
            print(f"Time difference from Gaia epoch: {dt_years:.3f} years")
        
        return obs_date
    
    def _apply_proper_motion_correction(self, gaia_table, obs_time, wcs):
        """Apply proper motion correction using astropy's built-in method."""
        if self.verbose : 
            print("Applying proper motion correction...")
        
        # Get original and corrected coordinates
        gaia_coords_orig, gaia_coords_corrected = self._correct_positions_for_proper_motion_astropy(
            gaia_table, obs_time, self.gaia_epoch)
        
        # Add corrected positions to the table
        gaia_table['ra_corrected'] = gaia_coords_corrected.ra.deg
        gaia_table['dec_corrected'] = gaia_coords_corrected.dec.deg
        
        # Convert to pixel coordinates for both original and corrected positions
        gaia_pixels_orig = wcs.world_to_pixel(gaia_coords_orig)
        gaia_pixels_corrected = wcs.world_to_pixel(gaia_coords_corrected)
        
        gaia_table['x_orig'] = gaia_pixels_orig[0]
        gaia_table['y_orig'] = gaia_pixels_orig[1]
        gaia_table['x_corrected'] = gaia_pixels_corrected[0]
        gaia_table['y_corrected'] = gaia_pixels_corrected[1]
        
        # Calculate and report position shifts (handle NaN values properly)
        ra_shift_arcsec = (gaia_coords_corrected.ra - gaia_coords_orig.ra).to(u.arcsec)
        dec_shift_arcsec = (gaia_coords_corrected.dec - gaia_coords_orig.dec).to(u.arcsec)
        
        # Calculate shifts safely, handling NaN values
        valid_ra_shifts = ra_shift_arcsec[np.isfinite(ra_shift_arcsec)]
        valid_dec_shifts = dec_shift_arcsec[np.isfinite(dec_shift_arcsec)]
        valid_x_shifts = gaia_table['x_corrected'] - gaia_table['x_orig']
        valid_y_shifts = gaia_table['y_corrected'] - gaia_table['y_orig']
        valid_x_shifts = valid_x_shifts[np.isfinite(valid_x_shifts)]
        valid_y_shifts = valid_y_shifts[np.isfinite(valid_y_shifts)]
        
        if self.verbose : 
            print(f"Added corrected positions for {len(gaia_table)} sources")
        
            if len(valid_ra_shifts) > 0:
                print(f"Max shift: RA = {np.max(np.abs(valid_ra_shifts)):.2f}, Dec = {np.max(np.abs(valid_dec_shifts)):.2f}")
                print(f"Mean shift: RA = {np.mean(np.abs(valid_ra_shifts)):.2f}, Dec = {np.mean(np.abs(valid_dec_shifts)):.2f}")
            else:
                print("No valid position shifts calculated (all sources have zero proper motion)")
            if len(valid_x_shifts) > 0:
                print(f"Max pixel shift: X = {np.max(np.abs(valid_x_shifts)):.2f} px, Y = {np.max(np.abs(valid_y_shifts)):.2f} px")
                print(f"Mean pixel shift: X = {np.mean(np.abs(valid_x_shifts)):.2f} px, Y = {np.mean(np.abs(valid_y_shifts)):.2f} px")
            else:
                print("No valid pixel shifts calculated")
        
        return gaia_table
    
    def _add_pixel_coordinates(self, gaia_table, wcs):
        """Add pixel coordinates for original positions only."""
        # Create SkyCoord from RA/Dec
        if hasattr(gaia_table['ra'], 'unit'):
            coords = SkyCoord(ra=gaia_table['ra'], dec=gaia_table['dec'])
        else:
            coords = SkyCoord(ra=gaia_table['ra']*u.deg, dec=gaia_table['dec']*u.deg)
        
        # Convert to pixel coordinates
        pixels = wcs.world_to_pixel(coords)
        gaia_table['x_orig'] = pixels[0]
        gaia_table['y_orig'] = pixels[1]
        
        return gaia_table
    
    def _correct_positions_for_proper_motion_astropy(self, gaia_table, obs_time, ref_epoch=Time('2016-01-01T00:00:00')):
        """
        Correct stellar positions for proper motion using astropy's apply_space_motion method.
        
        Parameters:
        -----------
        gaia_table : astropy.table.Table
            Gaia catalog with ra, dec, pmra, pmdec columns
        obs_time : astropy.time.Time
            Observation time
        ref_epoch : astropy.time.Time
            Reference epoch (default: J2016.0 for Gaia)
        
        Returns:
        --------
        tuple
            (original_coords, corrected_coords) as SkyCoord objects
        """
        # Handle units properly
        if hasattr(gaia_table['ra'], 'unit'):
            ra = gaia_table['ra']
            dec = gaia_table['dec']
            pmra = gaia_table['pmra'] if hasattr(gaia_table['pmra'], 'unit') else gaia_table['pmra'] * u.mas/u.yr
            pmdec = gaia_table['pmdec'] if hasattr(gaia_table['pmdec'], 'unit') else gaia_table['pmdec'] * u.mas/u.yr
        else:
            ra = gaia_table['ra'] * u.deg
            dec = gaia_table['dec'] * u.deg
            pmra = gaia_table['pmra'] * u.mas/u.yr
            pmdec = gaia_table['pmdec'] * u.mas/u.yr
        
        # Handle missing/invalid proper motions - set them to zero
        # This prevents ERFA warnings and NaN values
        pmra_clean = np.where(np.isfinite(pmra.value), pmra.value, 0.0) * pmra.unit
        pmdec_clean = np.where(np.isfinite(pmdec.value), pmdec.value, 0.0) * pmdec.unit
        
        if self.verbose:
            nan_pmra = np.sum(~np.isfinite(pmra.value))
            nan_pmdec = np.sum(~np.isfinite(pmdec.value))
            if nan_pmra > 0 or nan_pmdec > 0:
                print(f"  Setting {nan_pmra} invalid pmra and {nan_pmdec} invalid pmdec values to zero")
        
        # Create SkyCoord object with proper motions at reference epoch
        # Suppress ERFA warnings during coordinate creation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=warnings.ErfaWarning)
            coords_at_ref_epoch = SkyCoord(ra=ra, dec=dec, 
                                          pm_ra_cosdec=pmra_clean, pm_dec=pmdec_clean,
                                          frame='icrs', obstime=ref_epoch)
            
            # Apply space motion to observation time
            coords_at_obs_time = coords_at_ref_epoch.apply_space_motion(new_obstime=obs_time)
        
        return coords_at_ref_epoch, coords_at_obs_time
    
    def filter_close_sources(self, gaia_table, threshold=3*u.arcsec):
        """
        Filter out sources that are too close to each other.
        
        Parameters:
        -----------
        gaia_table : astropy.table.Table
            Gaia catalog
        threshold : astropy.units.Quantity
            Minimum separation threshold (default: 3 arcsec)
            
        Returns:
        --------
        astropy.table.Table
            Filtered catalog with isolated sources
        """
        if len(gaia_table) == 0:
            return gaia_table
            
        # Use corrected coordinates if available, otherwise original
        if 'ra_corrected' in gaia_table.colnames:
            coords = SkyCoord(ra=gaia_table['ra_corrected']*u.deg, 
                            dec=gaia_table['dec_corrected']*u.deg)
        else:
            coords = SkyCoord(ra=gaia_table['ra'], dec=gaia_table['dec'], unit=(u.deg, u.deg))
        
        # Compute pairwise separations  
        separations = coords[:, None].separation(coords[None, :])
        n_stars = len(coords)
        
        # Create mask for stars to remove (keep only isolated stars)
        mask_to_remove = np.zeros(n_stars, dtype=bool)
        
        for i in range(n_stars):
            # Check if this star has any neighbor closer than threshold (excluding itself)
            close_neighbors = (separations[i] < threshold) & (separations[i] > 0*u.arcsec)
            if np.any(close_neighbors):
                mask_to_remove[i] = True
        
        if self.verbose : 
            print(f"Stars before filtering: {len(gaia_table)}")
            print(f"Stars to remove (too close to others): {np.sum(mask_to_remove)}")
        
        # Filter results (keep stars that are NOT too close to others)
        filtered_table = gaia_table[~mask_to_remove]
        if self.verbose : 
            print(f"Stars after filtering: {len(filtered_table)}")
        
        return filtered_table
    
    def get_stellar_sample(self, lv1_filename: str, lv1_path: str, type_focus: str = "focus",
                          star_prob_threshold: float = 0.5,
                          mag_range: tuple = (12, 18),
                          filter_close: bool = True,
                          ruwe_max: float = 1.4,
                          custom_columns: Optional[List[str]] = None,
                          use_all_columns: bool = False,
                          extract_crops: bool = False,
                          crop_size: int = 16,
                          search_method: str = "rectangular",
                          bad_pixel_strategy: str = "filter") -> Table:
        """
        Get a clean sample of stellar sources for astrometric analysis.
        
        Parameters:
        -----------
        lv1_filename : str
            Euclid image filename
        lv1_path : str  
            Path to image data
        type_focus : str
            Focus type
        star_prob_threshold : float
            Minimum stellar probability
        mag_range : tuple
            G magnitude range (min, max)
        filter_close : bool
            Remove close source pairs
        ruwe_max : float
            Maximum RUWE value
        custom_columns : list, optional
            Custom list of columns to retrieve
        use_all_columns : bool
            If True, retrieve all available columns
        extract_crops : bool
            If True, extract star crops from the image (default: False)
        crop_size : int
            Size of the square crops to extract in pixels (default: 16)
        search_method : str
            Search method to use: "rectangular" (default) or "circular"
        bad_pixel_strategy : str
            Strategy for handling bad pixels: "filter" (default) to remove sources with 
            bad pixels, or "correct" to fix bad pixels in place
            
        Returns:
        --------
        astropy.table.Table
            Clean stellar catalog
        """
        additional_filters = {
            'g_mag_range': mag_range,
            'ruwe_max': ruwe_max
        }
        
        # Query and correct positions
        gaia_table = self.query_image_field(
            lv1_filename, lv1_path, type_focus,
            star_prob_threshold=star_prob_threshold,
            apply_proper_motion=True,
            additional_filters=additional_filters,
            custom_columns=custom_columns,
            use_all_columns=use_all_columns,
            extract_crops=extract_crops,
            crop_size=crop_size,
            search_method=search_method,
            filter_close_sources=filter_close,  # Use crop-size-based filtering
            bad_pixel_strategy=bad_pixel_strategy
        )
        
        # Note: filter_close_sources parameter now handles crop-size-based filtering
        # The old filter_close_sources method is kept for backward compatibility
        
        return gaia_table
        
    def build_advanced_query(
        self,
        coordinates: Union[SkyCoord, tuple],
        radius: Union[float, u.Quantity] = 1.0 * u.deg,
        max_sources: int = 50000,
        
        # Photometry filters
        g_mag_range: Optional[tuple] = None,
        bp_mag_range: Optional[tuple] = None,
        rp_mag_range: Optional[tuple] = None,
        color_range: Optional[Dict[str, tuple]] = None,  # e.g., {'bp_rp': (0.5, 2.0)}
        
        # Astrometry filters
        parallax_range: Optional[tuple] = None,
        parallax_over_error_min: Optional[float] = None,
        pm_range: Optional[Dict[str, tuple]] = None,  # e.g., {'pmra': (-10, 10), 'pmdec': (-10, 10)}
        pm_total_max: Optional[float] = None,
        ruwe_max: Optional[float] = 1.4,
        
        # Data quality filters
        visibility_periods_used_min: Optional[int] = None,
        astrometric_gof_al_max: Optional[float] = None,
        duplicated_source: bool = False,
        
        # Special filters
        variable_flag: Optional[str] = None,  # 'VARIABLE', 'NOT_AVAILABLE', 'CONSTANT'
        in_qso_candidates: Optional[bool] = None,
        in_galaxy_candidates: Optional[bool] = None,
        
        # Output control
        custom_columns: Optional[List[str]] = None,
        order_by: str = 'phot_g_mean_mag',
        order_desc: bool = False,
        
        # Performance optimization
        estimate_count: bool = True,
        chunk_size: Optional[int] = None,
        
        # Validation
        validate_region: bool = True
    ) -> str:
        """
        Build an advanced ADQL query with comprehensive filtering options.
        
        Parameters:
            coordinates: SkyCoord object or (ra, dec) tuple in degrees
            radius: Search radius (degrees or astropy Quantity)
            max_sources: Maximum number of sources to retrieve
            
            # Photometry
            g_mag_range: (min, max) G magnitude range
            bp_mag_range: (min, max) BP magnitude range  
            rp_mag_range: (min, max) RP magnitude range
            color_range: Dict of color indices and ranges, e.g., {'bp_rp': (0.5, 2.0)}
            
            # Astrometry
            parallax_range: (min, max) parallax range in mas
            parallax_over_error_min: Minimum parallax/parallax_error ratio
            pm_range: Dict of proper motion ranges, e.g., {'pmra': (-10, 10)}
            pm_total_max: Maximum total proper motion in mas/yr
            ruwe_max: Maximum RUWE value
            
            # Data quality
            visibility_periods_used_min: Minimum visibility periods
            astrometric_gof_al_max: Maximum astrometric goodness of fit
            duplicated_source: Include duplicated sources
            
            # Special astronomical objects
            variable_flag: Filter by variability ('VARIABLE', 'NOT_AVAILABLE', 'CONSTANT')
            in_qso_candidates: Filter QSO candidates
            in_galaxy_candidates: Filter galaxy candidates
            
            # Output control
            custom_columns: Custom column list (overrides defaults)
            order_by: Column to order results by
            order_desc: Order in descending order
            
            # Performance
            estimate_count: Estimate result count before running query
            chunk_size: Process results in chunks
            validate_region: Validate search region parameters
            
        Returns:
            str: Formatted ADQL query string
        """
        
        # Parse coordinates
        if isinstance(coordinates, tuple):
            ra_center, dec_center = coordinates
        else:
            ra_center = coordinates.ra.deg
            dec_center = coordinates.dec.deg
            
        # Parse radius
        if hasattr(radius, 'to'):
            radius_deg = radius.to(u.deg).value
        else:
            radius_deg = float(radius)
            
        # Validation
        if validate_region:
            self._validate_search_region(ra_center, dec_center, radius_deg, max_sources)
            
        # Build conditions
        conditions = self._build_spatial_condition(ra_center, dec_center, radius_deg)
        conditions.extend(self._build_photometry_conditions(g_mag_range, bp_mag_range, rp_mag_range, color_range))
        conditions.extend(self._build_astrometry_conditions(parallax_range, parallax_over_error_min, 
                                                           pm_range, pm_total_max, ruwe_max))
        conditions.extend(self._build_quality_conditions(visibility_periods_used_min, astrometric_gof_al_max, 
                                                        duplicated_source))
        conditions.extend(self._build_special_conditions(variable_flag, in_qso_candidates, in_galaxy_candidates))
        
        # Build column list
        columns = custom_columns if custom_columns else self.default_columns
        column_str = ", ".join(columns)
        
        # Build ORDER BY clause
        order_clause = f"ORDER BY {order_by}"
        if order_desc:
            order_clause += " DESC"
            
        # Construct final query
        where_clause = " AND\n    ".join(conditions)
        
        query = f"""
SELECT TOP {max_sources}
    {column_str}
FROM gaiadr3.gaia_source
WHERE
    {where_clause}
{order_clause}
"""
        
        return query.strip()
    
    def _build_spatial_condition(self, ra_center: float, dec_center: float, radius_deg: float) -> List[str]:
        """Build spatial search condition."""
        return [f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_center}, {dec_center}, {radius_deg})) = 1"]
    
    def _build_photometry_conditions(self, g_mag_range, bp_mag_range, rp_mag_range, color_range) -> List[str]:
        """Build photometry-related conditions."""
        conditions = ["phot_g_mean_mag IS NOT NULL"]
        
        if g_mag_range:
            conditions.append(f"phot_g_mean_mag BETWEEN {g_mag_range[0]} AND {g_mag_range[1]}")
        if bp_mag_range:
            conditions.append(f"phot_bp_mean_mag BETWEEN {bp_mag_range[0]} AND {bp_mag_range[1]}")
        if rp_mag_range:
            conditions.append(f"phot_rp_mean_mag BETWEEN {rp_mag_range[0]} AND {rp_mag_range[1]}")
            
        if color_range:
            for color, (min_val, max_val) in color_range.items():
                if color == 'bp_rp':
                    conditions.append(f"(phot_bp_mean_mag - phot_rp_mean_mag) BETWEEN {min_val} AND {max_val}")
                elif color == 'g_bp':
                    conditions.append(f"(phot_g_mean_mag - phot_bp_mean_mag) BETWEEN {min_val} AND {max_val}")
                elif color == 'g_rp':
                    conditions.append(f"(phot_g_mean_mag - phot_rp_mean_mag) BETWEEN {min_val} AND {max_val}")
                    
        return conditions
    
    def _build_astrometry_conditions(self, parallax_range, parallax_over_error_min, 
                                   pm_range, pm_total_max, ruwe_max) -> List[str]:
        """Build astrometry-related conditions."""
        conditions = []
        
        if parallax_range:
            conditions.append(f"parallax BETWEEN {parallax_range[0]} AND {parallax_range[1]}")
        if parallax_over_error_min:
            conditions.append(f"parallax/parallax_error > {parallax_over_error_min}")
        if ruwe_max:
            conditions.append(f"ruwe < {ruwe_max}")
            
        if pm_range:
            for pm_component, (min_val, max_val) in pm_range.items():
                conditions.append(f"{pm_component} BETWEEN {min_val} AND {max_val}")
                conditions.append(f"{pm_component} IS NOT NULL")
                
        if pm_total_max:
            conditions.append(f"SQRT(pmra*pmra + pmdec*pmdec) < {pm_total_max}")
            conditions.extend(["pmra IS NOT NULL", "pmdec IS NOT NULL"])
            
        return conditions
    
    def _build_quality_conditions(self, visibility_periods_used_min, astrometric_gof_al_max, 
                                duplicated_source) -> List[str]:
        """Build data quality conditions."""
        conditions = []
        
        if visibility_periods_used_min:
            conditions.append(f"visibility_periods_used >= {visibility_periods_used_min}")
        if astrometric_gof_al_max:
            conditions.append(f"astrometric_gof_al < {astrometric_gof_al_max}")
        if not duplicated_source:
            conditions.append("duplicated_source = 'false'")
            
        return conditions
    
    def _build_special_conditions(self, variable_flag, in_qso_candidates, in_galaxy_candidates) -> List[str]:
        """Build conditions for special astronomical objects."""
        conditions = []
        
        if variable_flag:
            conditions.append(f"phot_variable_flag = '{variable_flag}'")
        if in_qso_candidates is not None:
            if in_qso_candidates:
                conditions.append("in_qso_candidates = 'true'")
            else:
                conditions.append("in_qso_candidates = 'false'")
        if in_galaxy_candidates is not None:
            if in_galaxy_candidates:
                conditions.append("in_galaxy_candidates = 'true'")
            else:
                conditions.append("in_galaxy_candidates = 'false'")
                
        return conditions
    
    def _validate_search_region(self, ra: float, dec: float, radius: float, max_sources: int):
        """Validate search parameters."""
        if not (0 <= ra <= 360):
            raise ValueError(f"RA must be between 0 and 360 degrees, got {ra}")
        if not (-90 <= dec <= 90):
            raise ValueError(f"Dec must be between -90 and 90 degrees, got {dec}")
        if radius <= 0:
            raise ValueError(f"Radius must be positive, got {radius}")
        if radius > 10:
            warnings.warn(f"Large search radius ({radius} deg) may return many sources or timeout")
        if max_sources > 500000:
            warnings.warn(f"Requesting {max_sources} sources may cause timeout or memory issues")
    
    def execute_query(self, query: str, **kwargs) -> Table:
        """Execute the query using astroquery.gaia."""
        job = Gaia.launch_job_async(query, **kwargs)
        return job.get_results()
    
    def estimate_source_count(self, query: str) -> int:
        """Estimate the number of sources that would be returned."""
        count_query = query.replace("SELECT TOP", "SELECT COUNT(*) AS count FROM (SELECT TOP", 1)
        count_query += ") AS subquery"
        
        job = Gaia.launch_job_async(count_query)
        result = job.get_results()
        return int(result['count'][0])
    
    def _detect_bad_pixels_in_crop(self, crop: np.ndarray, hot_pixel_threshold: float, 
                                  min_distance_from_center: float) -> bool:
        """
        Detect if a crop contains bad/hot pixels that should be filtered or corrected.
        
        Parameters:
        -----------
        crop : np.ndarray
            Image crop to analyze
        hot_pixel_threshold : float
            Threshold multiplier for hot pixel detection
        min_distance_from_center : float
            Minimum distance from center to consider for bad pixel detection
            
        Returns:
        --------
        bool
            True if bad pixels are detected, False otherwise
        """
        crop_median = np.median(crop)
        threshold = crop_median * hot_pixel_threshold
        
        # Calculate crop center
        center_y = crop.shape[0] / 2.0
        center_x = crop.shape[1] / 2.0
        
        # Scan the crop for hot pixels outside the center protection region
        for y in range(crop.shape[0]):
            for x in range(crop.shape[1]):
                pixel_value = crop[y, x]
                
                # Check if current pixel is a hot pixel
                if pixel_value > threshold:
                    # Calculate distance from center
                    distance_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    
                    # If hot pixel is far enough from center, consider it a bad pixel
                    if distance_from_center >= min_distance_from_center:
                        return True
        
        return False
    
    def _correct_bad_pixels(self, img: np.ndarray, hot_pixel_threshold: float = 3.0, 
                           box_size: int = 3, min_distance_from_center: float = 6.0) -> np.ndarray:
        """ 
        Detect and correct hot pixels anywhere in the image by replacing them
        with the median of surrounding pixels, but only if they are at a minimum
        distance from the center (to preserve the star signal).
        
        Parameters:
        -----------
        img : np.ndarray
            Input image crop
        hot_pixel_threshold : float
            Threshold multiplier for hot pixel detection. A pixel is considered hot
            if it's greater than hot_pixel_threshold * median(img) (default: 3.0)
        box_size : int
            Size of the box around each pixel for median calculation (default: 3)
        min_distance_from_center : float
            Minimum distance from image center (in pixels) to correct hot pixels.
            Pixels closer to center than this distance will not be corrected to
            preserve the star signal (default: 6.0)
            
        Returns:
        --------
        np.ndarray
            Corrected image with hot pixels replaced (excluding center region)
        """
        img_corrected = img.copy()
        img_median = np.median(img)
        threshold = img_median * hot_pixel_threshold
        half_box = box_size // 2
        
        # Calculate image center
        center_y = img.shape[0] / 2.0
        center_x = img.shape[1] / 2.0
        
        hot_pixels_corrected = 0
        hot_pixels_skipped_center = 0
        
        # Scan the entire image for hot pixels
        for y in range(img.shape[0]):
            for x in range(img.shape[1]):
                pixel_value = img[y, x]
                
                # Check if current pixel is a hot pixel
                if pixel_value > threshold:
                    # Calculate distance from center
                    distance_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    
                    # Only correct if far enough from center
                    if distance_from_center >= min_distance_from_center:
                        # Define a box around the current pixel
                        y_min = max(0, y - half_box)
                        y_max = min(img.shape[0], y + half_box + 1)
                        x_min = max(0, x - half_box)
                        x_max = min(img.shape[1], x + half_box + 1)
                        
                        # Extract the box around the current pixel
                        box = img[y_min:y_max, x_min:x_max]
                        
                        # Create mask to exclude the current pixel
                        box_center_y = y - y_min
                        box_center_x = x - x_min
                        mask = np.ones(box.shape, dtype=bool)
                        mask[box_center_y, box_center_x] = False
                        
                        # Compute the median of the surrounding pixels (excluding the current pixel)
                        surrounding_pixels = box[mask]
                        if len(surrounding_pixels) > 0:
                            median_value = np.median(surrounding_pixels)
                            # Replace the hot pixel with the median value
                            img_corrected[y, x] = median_value
                            hot_pixels_corrected += 1
                            
                            if self.verbose:
                                print(f"Hot pixel at ({x}, {y}): {pixel_value:.1f} > {threshold:.1f}, "
                                      f"distance={distance_from_center:.1f}, replaced with {median_value:.1f}")
                    else:
                        hot_pixels_skipped_center += 1
                        if self.verbose:
                            print(f"Hot pixel at ({x}, {y}): {pixel_value:.1f} > {threshold:.1f}, "
                                  f"distance={distance_from_center:.1f} < {min_distance_from_center:.1f}, SKIPPED (too close to center)")
        
        if self.verbose and (hot_pixels_corrected > 0 or hot_pixels_skipped_center > 0):
            print(f"Bad pixel correction: {hot_pixels_corrected} corrected, {hot_pixels_skipped_center} skipped (near center)")
        
        return img_corrected

# Example usage functions for EuclidGaiaQuery
def example_query_euclid_field(lv1_filename: str, lv1_path: str, type_focus: str = "focus") -> Table:
    """
    Example usage of EuclidGaiaQuery for a single Euclid field.
    
    Parameters:
    -----------
    lv1_filename : str
        Euclid image filename
    lv1_path : str
        Path to image data
    type_focus : str
        Focus type ("focus" or "finefocus")
        
    Returns:
    --------
    astropy.table.Table
        Gaia catalog with proper motion corrected positions
    """
    gaia_query = EuclidGaiaQuery()
    
    # Get stellar sample with default parameters
    stellar_catalog = gaia_query.get_stellar_sample(
        lv1_filename=lv1_filename,
        lv1_path=lv1_path,
        type_focus=type_focus,
        star_prob_threshold=0.7,  # Higher stellar probability
        mag_range=(12, 18),       # Good magnitude range for astrometry
        filter_close=True,        # Remove close pairs
        ruwe_max=1.4             # Good astrometric quality
    )
    
    return stellar_catalog

def example_batch_query_euclid(df, type_focus: str = "focus", max_images: int = 10) -> Dict[str, Table]:
    """
    Example batch processing of multiple Euclid images.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with 'lv1_filename' and 'lv1_path' columns
    type_focus : str
        Focus type
    max_images : int
        Maximum number of images to process
        
    Returns:
    --------
    dict
        Dictionary mapping filenames to Gaia catalogs
    """
    gaia_query = EuclidGaiaQuery()
    catalogs = {}
    
    for idx, row in df.head(max_images).iterrows():
        try:
            catalog = gaia_query.get_stellar_sample(
                lv1_filename=row['lv1_filename'],
                lv1_path=row['lv1_path'],
                type_focus=type_focus
            )
            catalogs[row['lv1_filename']] = catalog
            print(f"Processed {row['lv1_filename']}: {len(catalog)} sources")
        except Exception as e:
            print(f"Error processing {row['lv1_filename']}: {e}")
            
    return catalogs

def example_extract_star_crops(lv1_filename: str, lv1_path: str, type_focus: str = "focus", 
                              crop_size: int = 16) -> Table:
    """
    Example usage of EuclidGaiaQuery with star crop extraction.
    
    Parameters:
    -----------
    lv1_filename : str
        Euclid image filename
    lv1_path : str
        Path to image data
    type_focus : str
        Focus type ("focus" or "finefocus")
    crop_size : int
        Size of star crops to extract
        
    Returns:
    --------
    astropy.table.Table
        Gaia catalog with star crops included
    """
    gaia_query = EuclidGaiaQuery(verbose=True)
    
    # Get stellar sample with crop extraction enabled
    stellar_catalog = gaia_query.get_stellar_sample(
        lv1_filename=lv1_filename,
        lv1_path=lv1_path,
        type_focus=type_focus,
        star_prob_threshold=0.7,
        mag_range=(12, 18),
        filter_close=True,
        ruwe_max=1.4,
        extract_crops=True,  # Enable crop extraction
        crop_size=crop_size
    )
    
    # Print information about extracted crops
    if len(stellar_catalog) > 0:
        crops_available = sum(1 for crop in stellar_catalog['crop_orig'] if crop is not None)
        print(f"\nCrop extraction summary:")
        print(f"  - Total sources: {len(stellar_catalog)}")
        print(f"  - Sources with crops: {crops_available}")
        print(f"  - Crop size: {crop_size}x{crop_size} pixels")
        
        # Show first crop if available
        for i, crop in enumerate(stellar_catalog['crop_orig']):
            if crop is not None:
                print(f"  - First crop shape: {crop.shape}")
                print(f"  - First crop stats: min={crop.min():.2f}, max={crop.max():.2f}, mean={crop.mean():.2f}")
                break
    
    return stellar_catalog

def example_bad_pixel_filtering(lv1_filename: str, lv1_path: str, type_focus: str = "focus", 
                               crop_size: int = 16, strategy: str = "filter") -> Table:
    """
    Example usage of bad pixel filtering/correction in EuclidGaiaQuery.
    
    Parameters:
    -----------
    lv1_filename : str
        Euclid image filename
    lv1_path : str
        Path to image data
    type_focus : str
        Focus type ("focus" or "finefocus")
    crop_size : int
        Size of star crops to extract
    strategy : str
        Bad pixel strategy: "filter" to remove sources with bad pixels, 
        or "correct" to fix bad pixels
        
    Returns:
    --------
    astropy.table.Table
        Gaia catalog with star crops and bad pixel filtering/correction applied
    """
    gaia_query = EuclidGaiaQuery(verbose=True)
    
    print(f"\n=== Bad Pixel Handling Strategy: {strategy.upper()} ===")
    if strategy == "filter":
        print("Sources with bad pixels will be removed from the catalog")
    else:
        print("Bad pixels will be corrected in place")
    
    # Get stellar sample with crop extraction and bad pixel handling enabled
    stellar_catalog = gaia_query.get_stellar_sample(
        lv1_filename=lv1_filename,
        lv1_path=lv1_path,
        type_focus=type_focus,
        star_prob_threshold=0.7,
        mag_range=(12, 18),
        filter_close=True,
        ruwe_max=1.4,
        extract_crops=True,  # Enable crop extraction
        crop_size=crop_size,
        bad_pixel_strategy=strategy
    )
    
    # Print information about extracted crops
    if len(stellar_catalog) > 0:
        if 'star_crops' in stellar_catalog.colnames:
            crops_available = len(stellar_catalog)
            print(f"\nBad pixel {strategy} summary:")
            print(f"  - Final sources with crops: {crops_available}")
            print(f"  - Crop size: {crop_size}x{crop_size} pixels")
            
            # Show first crop if available
            if crops_available > 0:
                first_crop = stellar_catalog['star_crops'][0]
                print(f"  - First crop shape: {first_crop.shape}")
                print(f"  - First crop stats: min={first_crop.min():.2f}, max={first_crop.max():.2f}, mean={first_crop.mean():.2f}")
        else:
            print(f"No star crops found in the catalog")
    
    return stellar_catalog

def example_detect_bad_pixels(lv1_filename: str, lv1_path: str, type_focus: str = "focus", 
                            crop_size: int = 16, hot_pixel_threshold: float = 3.0) -> Table:
    """
    Example usage of bad pixel detection in EuclidGaiaQuery.
    
    Parameters:
    -----------
    lv1_filename : str
        Euclid image filename
    lv1_path : str
        Path to image data
    type_focus : str
        Focus type ("focus" or "finefocus")
    crop_size : int
        Size of star crops to extract
    hot_pixel_threshold : float
        Threshold for hot pixel detection (default: 3.0)
        
    Returns:
    --------
    astropy.table.Table
        Gaia catalog with bad pixel detection results
    """
    gaia_query = EuclidGaiaQuery(verbose=True)
    
    # Get stellar sample without crop extraction
    stellar_catalog = gaia_query.get_stellar_sample(
        lv1_filename=lv1_filename,
        lv1_path=lv1_path,
        type_focus=type_focus,
        star_prob_threshold=0.7,
        mag_range=(12, 18),
        filter_close=True,
        ruwe_max=1.4,
        extract_crops=False  # Disable crop extraction
    )
    
    # Perform bad pixel detection on each star position
    for row in stellar_catalog:
        if 'x_corrected' in row.colnames and 'y_corrected' in row.colnames:
            x_center = int(np.round(row['x_corrected']))
            y_center = int(np.round(row['y_corrected']))
            
            # Define crop boundaries
            x_min = max(x_center - crop_size//2, 0)
            x_max = min(x_center + crop_size//2, 2040)  # 2040 is the detector size
            y_min = max(y_center - crop_size//2, 0)
            y_max = min(y_center + crop_size//2, 2040)
            
            # Extract crop
            crop = lv1_path[y_min:y_max, x_min:x_max]
            
            # Detect bad pixels in the crop
            has_bad_pixels = gaia_query._detect_bad_pixels_in_crop(crop, hot_pixel_threshold=hot_pixel_threshold)
            row['has_bad_pixels'] = has_bad_pixels
    
        return stellar_catalog

    
    





