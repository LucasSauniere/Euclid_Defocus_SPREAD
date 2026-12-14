"""
Tools for analyzing Zernike coefficient predictions across detectors.

This module provides classes and functions for:
- Processing predicted Zernike coefficients (defocus, trefoil, etc.) for multiple detectors
- Fitting V-shaped (absolute value) relationships between true and predicted aberrations
- Computing quality metrics (R², RMSE)
- Visualizing results in detector grid layouts
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from .general_tools import dfs
from .fitting_tools import AberrationFitter, ScaleFitter, FitResult

def denormalize_coefficients(type_focus, y_norm):
    from .constants import wfe_budget

    # Convert budgets (nm -> m), skipping piston term
    budgets_m = np.array(wfe_budget[type_focus][1:]) * 1e-9

    bmax_m = budgets_m.max()

    # Recompute weights used during normalization
    weights = np.sqrt(bmax_m / budgets_m)

    y_scaled_abs_max = 1e-9*wfe_budget[type_focus][1]
    y_unscaled = y_norm * y_scaled_abs_max

    # Undo coefficient-wise normalization
    coefficients = y_unscaled / weights
    # Returns denormalized coefficients in meters
    return coefficients
    
    # if type_focus == 'focus':
    #     bmax_m = budgets_m.max()

    #     # Recompute weights used during normalization
    #     weights = np.sqrt(bmax_m / budgets_m)

    #     y_scaled_abs_max = 1e-9*wfe_budget[type_focus][1]
    #     y_unscaled = y_norm * y_scaled_abs_max

    #     # Undo coefficient-wise normalization
    #     coefficients = y_unscaled / weights
    #     # Returns denormalized coefficients in meters
    #     return coefficients
    
    # else : 
    #     budgets_m[2] = budgets_m[1]  # Match defocus to astigmatism budget

    #     # Recover global scaling factor
    #     y_scaled_max = 1e9*wfe_budget[type_focus][1]
    #     # Undo global [-1, 1] scaling
    #     y_unscaled = y_norm * y_scaled_max

    #     # Undo defocus exaggeration
    #     y_unscaled[:, 2] /= 10

    #     # Undo coefficient-wise normalization
    #     coefficients = y_unscaled.copy()
    #     coefficients[:, :3] = budgets_m[:3] * coefficients[:, :3] / budgets_m.max()

        # return coefficients



class DetectorAberrationAnalyzer:
    """
    Analyzes Zernike coefficient predictions for multiple detectors.
    
    This class processes master tables and prediction files to fit V-shaped
    relationships between true and predicted Zernike coefficient values, 
    compute quality metrics, and generate visualizations.
    
    Attributes:
        type_focus: Type of focus data ('focus' or 'finefocus')
        aberration_type: Type of aberration to analyze ('defocus', 'trefoil_x', 'trefoil_y')
        zernike_index: Index of the Zernike coefficient in the predictions array
        dict_conditions: Dictionary of conditions for filtering sources
        detector_results: Dictionary storing analysis results for each detector
    """
    
    # Mapping of aberration types to Zernike coefficient indices
    ZERNIKE_INDICES = {
        'piston': 1,
        'tip': 2,
        'tilt': 3,
        'defocus': 4,
        'astigmatism_o': 5,
        'astigmatism_v': 6,
        'coma_v': 7,
        'coma_h': 8,
        'trefoil_v': 9,
        'trefoil_o': 10
    }

    # Mapping of aberration types to display labels
    ABERRATION_LABELS = {
        'piston': 'Piston',
        'tip': 'Tip',
        'tilt': 'Tilt',
        'defocus': 'Defocus',
        'astigmatism_o': 'Ob. Astigmatism',
        'astigmatism_v': 'Vert. Astigmatism',
        'coma_v': 'Vert. Coma',
        'coma_h': 'Horiz. Coma',
        'trefoil_v': 'Vert. Trefoil',
        'trefoil_o': 'Ob. Trefoil'
    }
    
    def __init__(
        self,
        type_focus: str,
        aberration_type: str = 'defocus',
        dict_conditions: Optional[Dict[str, any]] = None,
        base_path: Optional[str] = None,
        filter_saturated: bool = True,
        filter_multiple_sources: bool = True
    ):
        """
        Initialize the analyzer.
        
        Parameters:
            type_focus: Type of focus data ('focus' or 'finefocus')
            aberration_type: Type of aberration to analyze ('defocus', 'trefoil_x', 'trefoil_y')
            dict_conditions: Dictionary of conditions for filtering sources
            base_path: Base path for data files (auto-detected if None)
            filter_saturated: If True, exclude crops with saturated pixels
            filter_multiple_sources: If True, exclude crops with multiple detected sources
        """
        if aberration_type not in self.ZERNIKE_INDICES:
            raise ValueError(
                f"Invalid aberration_type '{aberration_type}'. "
                f"Must be one of {list(self.ZERNIKE_INDICES.keys())}"
            )
        
        self.type_focus = type_focus
        self.aberration_type = aberration_type
        self.zernike_index = self.ZERNIKE_INDICES[aberration_type]-2
        self.aberration_label = self.ABERRATION_LABELS[aberration_type]
        self.df_index = dfs['full'][type_focus]
        self.dict_conditions = dict_conditions if dict_conditions is not None else {}
        self.filter_saturated = filter_saturated
        self.filter_multiple_sources = filter_multiple_sources
        
        if base_path is None:
            from .config import code_path
            self.base_path = Path(code_path)
        else:
            self.base_path = Path(base_path)
        
        if base_path is None:
            from .config import data_path
            self.predictions_path = Path(data_path) / "Spread_predictions" / type_focus
        else:
            self.predictions_path = self.base_path / "data" / "Spread_predictions" / type_focus
        self.detector_results: Dict[str, Dict] = {}
        self.global_scale_factor: Optional[float] = None
    
    @staticmethod
    def get_all_detector_ids() -> List[str]:
        """
        Get list of all detector IDs in 4x4 grid.
        
        Returns:
            List of detector IDs: ['11', '12', ..., '44']
        """
        detector_ids = []
        for row in range(1, 5):
            for col in range(1, 5):
                detector_ids.append(f"{row}{col}")
        return detector_ids
    
    def load_predictions(
        self,
        detector_id,
        master_table,
                    ):
        import numpy as np 
        # Add defocus column
        master_table['defocus'] = master_table['test_id'].map(
            self.df_index.groupby('test_id')['defocus'].first().to_dict()
        )
        # Load predictions
        npz_path = self.predictions_path / f"predicted_zernike_coeffs_nidspos_{detector_id}_{self.type_focus}.npz"
        data = np.load(npz_path, allow_pickle=True)
        
        # Add predictions to master table using the selected Zernike index
        norm_data = data['predicted_coeffs'][:,:]
        master_table['aberration_pred_norm'] = norm_data[:, self.zernike_index]
        denorm_data = denormalize_coefficients(self.type_focus,norm_data)
        master_table['aberration_pred'] = list(denorm_data[:, self.zernike_index])
        return master_table
    
    @staticmethod
    def compute_scale_factor(
        all_defocus: np.ndarray,
        all_pred: np.ndarray,
        verbose: bool = False
    ) -> Tuple[float, float, float]:
        """
        Compute the optimal scale factor for predictions to match true defocus values.
        
        This method fits: |true_defocus| = scale * |pred_defocus|
        using least squares regression through the origin.
        
        Parameters:
            all_defocus: Array of true defocus values
            all_pred: Array of predicted aberration values (not rescaled)
            verbose: Whether to print fit quality metrics
            
        Returns:
            Tuple of (scale_factor, r_squared, rmse)
        """
        scale_fitter = ScaleFitter(verbose=verbose)
        return scale_fitter.compute_scale_factor(all_defocus, all_pred)
    
    def compute_global_scale_factor(
        self,
        master_table_builder,
        detector_ids: Optional[List[str]] = None,
        verbose: bool = True
    ) -> float:
        """
        Compute a global scale factor for defocus aberration using all detectors.
        
        This method aggregates data from all detectors, fits an absolute value function
        to the relationship between true defocus and raw predictions, and returns
        the optimal scale factor that makes predictions match the true defocus range.
        
        Parameters:
            master_table_builder: MasterTableBuilder instance
            detector_ids: List of detector IDs to use (all if None)
            verbose: Whether to print progress messages
            
        Returns:
            Global scale factor to apply to predictions
        """
        if self.aberration_type != 'defocus':
            if verbose:
                print("Global scale factor is only applicable for defocus aberration")
            return 1.0
        
        if detector_ids is None:
            detector_ids = self.get_all_detector_ids()
        
        if verbose:
            print(f"\nComputing global scale factor using {len(detector_ids)} detectors...")
        
        all_defocus_global = []
        all_pred_global = []
        
        # Collect data from all detectors
        for detector_id in detector_ids:
            try:
                # Load master table
                master_table, _, _, _ = master_table_builder.load_table(
                    detector_id=detector_id,
                    verbose=False
                )
                
                # Check if predictions file exists
                npz_path = self.predictions_path / f"predicted_zernike_coeffs_nidspos_{detector_id}_{self.type_focus}.npz"
                if not npz_path.exists():
                    continue
                
                # Load predictions
                master_table = self.load_predictions(detector_id, master_table)
                
                # Apply filtering conditions
                from .image_tools import MasterTableBuilder
                master_table_filtered = MasterTableBuilder.filter_conditions(
                    master_table,
                    self.dict_conditions,
                    verbose=False
                )

                
                # Apply quality flag filters
                if self.filter_saturated and 'flag_saturation' in master_table_filtered.columns:
                    master_table_filtered = master_table_filtered[~master_table_filtered['flag_saturation']]
                
                if self.filter_multiple_sources and 'flag_multiple_sources' in master_table_filtered.columns:
                    master_table_filtered = master_table_filtered[~master_table_filtered['flag_multiple_sources']]
                
                if len(master_table_filtered) == 0:
                    continue
                
                # Aggregate by source and test_id
                grouped = master_table_filtered.groupby(['source_id', 'test_id']).agg({
                    'defocus': 'first',
                    'aberration_pred': 'mean'
                }).reset_index()
                
                all_defocus_global.extend(grouped['defocus'].values)
                all_pred_global.extend(grouped['aberration_pred'].values)
                
            except Exception as e:
                if verbose:
                    print(f"  Warning: Could not load detector {detector_id}: {e}")
                continue
        
        if len(all_defocus_global) == 0:
            if verbose:
                print("  ⚠️  No data available for global scale factor computation")
            return 1.0
        
        all_defocus_global = np.array(all_defocus_global)
        all_pred_global = np.array(all_pred_global)
        
        if verbose:
            print(f"  Collected {len(all_defocus_global)} data points from all detectors")
        
        # Compute global scale factor using the dedicated method
        scale_factor, r_squared, rmse = self.compute_scale_factor(
            all_defocus_global,
            all_pred_global,
            verbose=False
        )
        
        if verbose:
            print(f"  ✓ Global scale factor: {scale_factor:.6f}")
            print(f"  ✓ Global fit R²: {r_squared:.4f}, RMSE: {rmse:.4f}")
        
        return scale_factor
    
    def process_detector(
        self,
        detector_id: str,
        master_table: pd.DataFrame,
        verbose: bool = True,
        global_scale_factor: Optional[float] = None
    ) -> Optional[Dict]:
        """
        Process a single detector's data.
        
        Parameters:
            detector_id: Detector ID (e.g., '11', '23')
            master_table: Master table with extended format
            verbose: Whether to print progress messages
            global_scale_factor: Optional global scale factor (used for defocus only)
            
        Returns:
            Dictionary with analysis results or None if processing failed
        """
        try:
            if verbose:
                print(f"Processing detector {detector_id}...")
            
            # Check if predictions file exists
            npz_path = self.predictions_path / f"predicted_zernike_coeffs_nidspos_{detector_id}_{self.type_focus}.npz"
            if not npz_path.exists():
                if verbose:
                    print(f"  ⚠️  File not found: {npz_path}")
                return None
            
            # Load predictions using the dedicated method
            master_table = self.load_predictions(detector_id, master_table)
            
            # Apply filtering conditions
            from .image_tools import MasterTableBuilder
            master_table_filtered = MasterTableBuilder.filter_conditions(
                master_table,
                self.dict_conditions,
                verbose=verbose
            )
            
            # Apply quality flag filters if flags exist
            initial_count = len(master_table_filtered)
            
            if self.filter_saturated and 'flag_saturation' in master_table_filtered.columns:
                master_table_filtered = master_table_filtered[~master_table_filtered['flag_saturation']]
                if verbose:
                    removed = initial_count - len(master_table_filtered)
                    print(f"  ✓ Removed {removed} observations with saturated pixels ({removed/initial_count*100:.1f}%)")
                initial_count = len(master_table_filtered)
            
            if self.filter_multiple_sources and 'flag_multiple_sources' in master_table_filtered.columns:
                master_table_filtered = master_table_filtered[~master_table_filtered['flag_multiple_sources']]
                if verbose:
                    removed = initial_count - len(master_table_filtered)
                    print(f"  ✓ Removed {removed} observations with multiple sources ({removed/initial_count*100:.1f}%)")
            
            if len(master_table_filtered) == 0:
                if verbose:
                    print(f"  ⚠️  No sources remaining after applying filters")
                return None
            
            if verbose:
                print(f"  ✓ Found {len(master_table_filtered)} observations from "
                      f"{master_table_filtered['source_id'].nunique()} sources")
            
            # Aggregate data points: for each (source_id, test_id) pair,
            # compute mean across all observations (obs_id) at that defocus position
            # This gives one prediction per star per defocus position
            grouped = master_table_filtered.groupby(['source_id', 'test_id']).agg({
                'defocus': 'first',  # Defocus is the same for all obs_id with same test_id
                'aberration_pred': 'mean'  # Average prediction across all observations
            }).reset_index()
            
            all_defocus = grouped['defocus'].values
            all_aberration_pred = grouped['aberration_pred'].values
            
            # Always compute the local (per-detector) scale factor
            if self.aberration_type == 'defocus':
                # For defocus, compute optimal scale factor using least squares
                local_scale_factor, _, _ = self.compute_scale_factor(
                    all_defocus,
                    all_aberration_pred,
                    verbose=False
                )
            else:
                # For trefoils, use simple max-based rescaling
                pred_max = master_table_filtered['aberration_pred'].max()
                true_max = master_table_filtered['defocus'].abs().max()
                local_scale_factor = true_max / pred_max if pred_max > 0 else 1.0
            
            # Determine which scale factor to use for rescaling
            if self.aberration_type == 'defocus' and global_scale_factor is not None:
                # Use global scale factor for defocus rescaling
                scale_factor_used = global_scale_factor
                if verbose:
                    print(f"  Local scale factor: {local_scale_factor:.6f}")
                    print(f"  Using global scale factor for rescaling: {scale_factor_used:.6f}")
            else:
                # Use local scale factor for rescaling
                scale_factor_used = local_scale_factor
                if verbose:
                    print(f"  Using local scale factor: {scale_factor_used:.6f}")
            
            all_aberration_pred_rescaled = all_aberration_pred * scale_factor_used
            
            # Choose fit type based on aberration type and perform fit
            if self.aberration_type == 'defocus':
                # Fit absolute value function for defocus
                fitter = AberrationFitter(fit_type='quad', verbose=False)
                # fitter = AberrationFitter(fit_type='absolute', verbose=False)
                fit_result = fitter.fit(all_defocus, all_aberration_pred_rescaled)
                fit_type = 'absolute'

            else:
                # Fit linear function for trefoils
                fitter = AberrationFitter(fit_type='linear', verbose=False)
                fit_result = fitter.fit(all_defocus, all_aberration_pred_rescaled)
                fit_type = 'linear'
            
            if verbose:
                print(f"  R² = {fit_result.r_squared:.4f}, RMSE = {fit_result.rmse:.4f}")
                if fit_type == 'absolute':
                    print(f"  Symmetry axis: {fit_result.additional_info['symmetry_axis']:.4f}")
                else:
                    print(f"  Slope: {fit_result.additional_info['slope']:.4f}, Offset: {fit_result.additional_info['offset']:.4f}")
            
            # Store results
            return {
                'all_defocus': all_defocus,
                'all_aberration_pred': all_aberration_pred_rescaled,
                'master_table_filtered': master_table_filtered,
                'fit_params': fit_result.fit_params,
                'fit_type': fit_result.fit_type,
                'r_squared': fit_result.r_squared,
                'rmse': fit_result.rmse,
                'scale_factor': scale_factor_used,  # The scale factor actually used for rescaling
                'local_scale_factor': local_scale_factor,  # The per-detector scale factor (always computed)
                'global_scale_factor': global_scale_factor,  # The global scale factor (None if not used)
                'fitter': fitter  # Store the fitter instance for predictions
            }
            
        except Exception as e:
            if verbose:
                print(f"  ⚠️  Error processing detector {detector_id}: {e}")
            return None
    
    def process_all_detectors(
        self,
        master_table_builder,
        detector_ids: Optional[List[str]] = None,
        verbose: bool = True,
        use_global_scale: bool = True
    ) -> Dict[str, Dict]:
        """
        Process all detectors.
        
        Parameters:
            master_table_builder: MasterTableBuilder instance
            detector_ids: List of detector IDs to process (all if None)
            verbose: Whether to print progress messages
            use_global_scale: If True and aberration_type is 'defocus', compute and use global scale factor
            
        Returns:
            Dictionary mapping detector_id to results
        """
        if detector_ids is None:
            detector_ids = self.get_all_detector_ids()
        
        if verbose:
            print(f"Processing {len(detector_ids)} detectors: {detector_ids}")
            if self.dict_conditions:
                print(f"Filter conditions: {self.dict_conditions}")
        
        # Compute global scale factor if requested and aberration is defocus
        global_scale_factor = None
        if use_global_scale and self.aberration_type == 'defocus':
            global_scale_factor = self.compute_global_scale_factor(
                master_table_builder,
                detector_ids=detector_ids,
                verbose=verbose
            )
            # Store as instance attribute for later access
            self.global_scale_factor = global_scale_factor
        
        self.detector_results = {}
        
        for detector_id in detector_ids:
            if verbose:
                print(f"\n{'='*60}")
            
            try:
                # Load master table
                master_table, _, _, _ = master_table_builder.load_table(
                    detector_id=detector_id,
                    verbose=False
                )
                
                # Process detector with global scale factor if available
                result = self.process_detector(
                    detector_id, 
                    master_table, 
                    verbose=verbose,
                    global_scale_factor=global_scale_factor
                )
                
                if result is not None:
                    self.detector_results[detector_id] = result
                    
            except FileNotFoundError as e:
                if verbose:
                    print(f"  ⚠️  File not found for detector {detector_id}: {e}")
            except Exception as e:
                if verbose:
                    print(f"  ⚠️  Error processing detector {detector_id}: {e}")
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Successfully processed {len(self.detector_results)} detectors")
            print(f"Detectors with results: {list(self.detector_results.keys())}")
        
        return self.detector_results
    
    def get_aggregate_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute aggregate statistics across all processed detectors.
        
        Returns:
            Dictionary with statistics for r_squared, rmse, and fit parameters
        """
        if not self.detector_results:
            return {}
        
        r_squared_values = [result['r_squared'] for result in self.detector_results.values()]
        rmse_values = [result['rmse'] for result in self.detector_results.values()]
        
        stats = {
            'r_squared': {
                'mean': np.mean(r_squared_values),
                'std': np.std(r_squared_values),
                'min': np.min(r_squared_values),
                'max': np.max(r_squared_values)
            },
            'rmse': {
                'mean': np.mean(rmse_values),
                'std': np.std(rmse_values),
                'min': np.min(rmse_values),
                'max': np.max(rmse_values)
            }
        }
        
        # Add fit-specific parameters
        if self.aberration_type == 'defocus':
            symmetry_values = [result['fit_params'][1] for result in self.detector_results.values()]
            stats['symmetry_axis'] = {
                'mean': np.mean(symmetry_values),
                'std': np.std(symmetry_values),
                'min': np.min(symmetry_values),
                'max': np.max(symmetry_values)
            }
        else:  # trefoil_x or trefoil_y
            slope_values = [result['fit_params'][0] for result in self.detector_results.values()]
            offset_values = [result['fit_params'][1] for result in self.detector_results.values()]
            stats['slope'] = {
                'mean': np.mean(slope_values),
                'std': np.std(slope_values),
                'min': np.min(slope_values),
                'max': np.max(slope_values)
            }
            stats['offset'] = {
                'mean': np.mean(offset_values),
                'std': np.std(offset_values),
                'min': np.min(offset_values),
                'max': np.max(offset_values)
            }
        
        return stats
    
    def print_summary_table(self):
        """Print a formatted summary table of all detector results."""
        print(f"\n{'='*80}")
        print("SUMMARY STATISTICS FOR ALL DETECTORS")
        print(f"{'='*80}")
        
        if self.aberration_type == 'defocus':
            # Table for defocus with symmetry axis
            print(f"{'Detector':<10} {'N Sources':<12} {'N Obs':<10} {'R²':<10} {'RMSE':<10} {'Symmetry':<10}")
            print(f"{'-'*80}")
            
            for row in range(4):
                for col in range(4):
                    detector_id = f"{row+1}{col+1}"
                    if detector_id in self.detector_results:
                        result = self.detector_results[detector_id]
                        n_sources = result['master_table_filtered']['source_id'].nunique()
                        n_obs = len(result['master_table_filtered'])
                        r_squared = result['r_squared']
                        rmse = result['rmse']
                        symmetry = result['fit_params'][1]
                        print(f"{detector_id:<10} {n_sources:<12} {n_obs:<10} "
                              f"{r_squared:<10.4f} {rmse:<10.4f} {symmetry:<10.4f}")
                    else:
                        print(f"{detector_id:<10} {'N/A':<12} {'N/A':<10} "
                              f"{'N/A':<10} {'N/A':<10} {'N/A':<10}")
        else:
            # Table for trefoils with slope and offset
            print(f"{'Detector':<10} {'N Sources':<12} {'N Obs':<10} {'R²':<10} {'RMSE':<10} {'Slope':<10} {'Offset':<10}")
            print(f"{'-'*80}")
            
            for row in range(4):
                for col in range(4):
                    detector_id = f"{row+1}{col+1}"
                    if detector_id in self.detector_results:
                        result = self.detector_results[detector_id]
                        n_sources = result['master_table_filtered']['source_id'].nunique()
                        n_obs = len(result['master_table_filtered'])
                        r_squared = result['r_squared']
                        rmse = result['rmse']
                        slope = result['fit_params'][0]
                        offset = result['fit_params'][1]
                        print(f"{detector_id:<10} {n_sources:<12} {n_obs:<10} "
                              f"{r_squared:<10.4f} {rmse:<10.4f} {slope:<10.4f} {offset:<10.4f}")
                    else:
                        print(f"{detector_id:<10} {'N/A':<12} {'N/A':<10} "
                              f"{'N/A':<10} {'N/A':<10} {'N/A':<10} {'N/A':<10}")
        
        print(f"{'='*80}")
    
    def print_aggregate_statistics(self):
        """Print aggregate statistics across all detectors."""
        stats = self.get_aggregate_statistics()
        
        if not stats:
            print("No detector results to aggregate!")
            return
        
        print(f"\n{'='*60}")
        print("AGGREGATE STATISTICS ACROSS ALL DETECTORS")
        print(f"{'='*60}")
        
        print(f"R² statistics:")
        print(f"  Mean: {stats['r_squared']['mean']:.4f}")
        print(f"  Std:  {stats['r_squared']['std']:.4f}")
        print(f"  Min:  {stats['r_squared']['min']:.4f}")
        print(f"  Max:  {stats['r_squared']['max']:.4f}")
        
        print(f"\nRMSE statistics:")
        print(f"  Mean: {stats['rmse']['mean']:.4f}")
        print(f"  Std:  {stats['rmse']['std']:.4f}")
        print(f"  Min:  {stats['rmse']['min']:.4f}")
        print(f"  Max:  {stats['rmse']['max']:.4f}")
        
        if self.aberration_type == 'defocus':
            print(f"\nSymmetry axis statistics:")
            print(f"  Mean: {stats['symmetry_axis']['mean']:.4f}")
            print(f"  Std:  {stats['symmetry_axis']['std']:.4f}")
            print(f"  Min:  {stats['symmetry_axis']['min']:.4f}")
            print(f"  Max:  {stats['symmetry_axis']['max']:.4f}")
        else:
            print(f"\nSlope statistics:")
            print(f"  Mean: {stats['slope']['mean']:.4f}")
            print(f"  Std:  {stats['slope']['std']:.4f}")
            print(f"  Min:  {stats['slope']['min']:.4f}")
            print(f"  Max:  {stats['slope']['max']:.4f}")
            
            print(f"\nOffset statistics:")
            print(f"  Mean: {stats['offset']['mean']:.4f}")
            print(f"  Std:  {stats['offset']['std']:.4f}")
            print(f"  Min:  {stats['offset']['min']:.4f}")
            print(f"  Max:  {stats['offset']['max']:.4f}")
        
        print(f"{'='*60}")
    
    def plot_defocus_grid(self, figsize: Tuple[int, int] = (24, 24)):
        """
        Create 4x4 grid plot of aberration prediction vs true defocus.
        
        Parameters:
            figsize: Figure size (width, height) in inches
        """
        fig, axes = plt.subplots(4, 4, figsize=figsize)
        
        # Build subtitle with filter conditions
        if self.dict_conditions:
            conditions_str = ", ".join([
                f"{k}: {v[0] if v[0] is not None else '-∞'}-{v[1] if v[1] is not None else '+∞'}"
                for k, v in self.dict_conditions.items()
            ])
            subtitle = f'{self.aberration_label} Prediction vs True Defocus - All Detectors ({conditions_str})'
        else:
            subtitle = f'{self.aberration_label} Prediction vs True Defocus - All Detectors'
        
        fig.suptitle(subtitle, fontweight='bold', y=0.995)
        
        # Create a common colormap for magnitude across all detectors
        all_mags = []
        for result in self.detector_results.values():
            unique_sources = result['master_table_filtered'].drop_duplicates('source_id')
            if 'phot_rp_mean_mag' in unique_sources.columns:
                all_mags.extend(unique_sources['phot_rp_mean_mag'].values)
        
        if len(all_mags) > 0:
            global_mag_min = np.min(all_mags)
            global_mag_max = np.max(all_mags)
        else:
            # Fallback if no magnitude data is available
            global_mag_min = 10
            global_mag_max = 20
        
        cmap = plt.cm.hot
        norm = plt.Normalize(vmin=global_mag_min, vmax=global_mag_max)
        
        # Iterate through the 4x4 grid
        for row in range(4):
            for col in range(4):
                detector_id = f"{row+1}{col+1}"
                ax = axes[row, col]
                
                if detector_id in self.detector_results:
                    result = self.detector_results[detector_id]
                    all_defocus = result['all_defocus']
                    all_aberration_pred = result['all_aberration_pred']
                    master_table_filtered = result['master_table_filtered']
                    fit_params = result['fit_params']
                    fit_type = result['fit_type']
                    r_squared = result['r_squared']
                    rmse = result['rmse']
                    
                    # Plot individual sources with magnitude coloring
                    for source_id in master_table_filtered['source_id'].unique():
                        master_table_star = master_table_filtered[
                            master_table_filtered['source_id'] == source_id
                        ]
                        mag = master_table_star['phot_rp_mean_mag'].iloc[0]
                        color = cmap(norm(mag))
                        aberration_means = master_table_star.groupby('defocus')['aberration_pred'].mean()
                        
                        # Rescale
                        aberration_pred_rescaled = aberration_means.values * result['scale_factor']
                        
                        ax.scatter(aberration_means.index, aberration_pred_rescaled,
                                  c=[color]*len(aberration_means), s=30, alpha=0.6, edgecolors='none')
                    
                    # Plot the fit
                    x_fit = np.linspace(all_defocus.min(), all_defocus.max(), 200)
                    fitter = result.get('fitter')
                    if fitter is not None:
                        y_fit = fitter.predict(x_fit, fit_params)
                    else:
                        # Fallback for legacy results without fitter
                        if fit_type == 'absolute':
                            # fitter_fallback = AberrationFitter(fit_type='absolute')
                            fitter_fallback = AberrationFitter(fit_type='quad')
                            y_fit = fitter_fallback.predict(x_fit, fit_params)
                        else:
                            fitter_fallback = AberrationFitter(fit_type='linear')
                            y_fit = fitter_fallback.predict(x_fit, fit_params)
                    
                    if fit_type == 'absolute':
                        symmetry_axis = fit_params[1]
                        ax.plot(x_fit, y_fit, 'k--', linewidth=1.5, alpha=0.7, label='Abs fit')
                        # Plot perfect prediction line (y = |x|)
                        y_perfect = np.abs(x_fit)
                        ax.plot(x_fit, y_perfect, 'g--', alpha=0.4, linewidth=1, label='True |x|')
                        # Mark symmetry axis
                        ax.axvline(symmetry_axis, color='red', linestyle=':', linewidth=1.5, alpha=0.6)
                    else:  # linear
                        ax.plot(x_fit, y_fit, 'k--', linewidth=1.5, alpha=0.7, label='Linear fit')
                        # Plot perfect prediction line (y = x for trefoils)
                        y_perfect = x_fit
                        ax.plot(x_fit, y_perfect, 'g--', alpha=0.4, linewidth=1, label='True x')
                    
                    # Labels and title
                    ax.set_title(f'Det {detector_id} (R²={r_squared:.3f}, RMSE={rmse:.2f})',
                                fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    
                    # Only show x-label on bottom row
                    if row == 3:
                        ax.set_xlabel('Defocus True')
                    
                    # Only show y-label on left column
                    if col == 0:
                        ax.set_ylabel(f'{self.aberration_label} Prediction (Rescaled)')
                    
                    # Add legend only to first subplot
                    if row == 0 and col == 0:
                        ax.legend(loc='upper left')
                else:
                    # No data for this detector
                    ax.text(0.5, 0.5, f'Det {detector_id}\nNo Data',
                           ha='center', va='center', color='gray',
                           transform=ax.transAxes)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                    ax.set_xticks([])
                    ax.set_yticks([])
        
        # Add a single colorbar for all subplots
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), aspect=40, pad=0.04, fraction=0.046)
        cbar.set_label('phot_rp_mean_mag')
        
        # plt.tight_layout()
        return fig
    
    def plot_symmetry_axis_grid(self, figsize: Tuple[int, int] = (16, 16)):
        """
        Create 4x4 grid visualization of symmetry axis values.
        
        Parameters:
            figsize: Figure size (width, height) in inches
        """
        fig, axes = plt.subplots(4, 4, figsize=figsize)
        fig.suptitle('Symmetry Axis Values Across All Detectors',
                    fontweight='bold')
        
        # Get min and max symmetry values for consistent color scaling
        if len(self.detector_results) > 0:
            symmetry_values_all = [
                result['fit_params'][1] for result in self.detector_results.values()
            ]
            vmin = min(symmetry_values_all)
            vmax = max(symmetry_values_all)
            vmean = np.mean(symmetry_values_all)
        else:
            vmin, vmax, vmean = 0, 1, 0.5
        
        # Use a diverging colormap centered on 0
        vmax_abs = max(abs(vmin), abs(vmax))
        norm = TwoSlopeNorm(vmin=-vmax_abs, vcenter=0, vmax=vmax_abs)
        cmap = plt.cm.bwr  # Blue-white-red with white at center (0)
        
        # Iterate through the 4x4 grid
        for row in range(4):
            for col in range(4):
                detector_id = f"{row+1}{col+1}"
                ax = axes[row, col]
                
                if detector_id in self.detector_results:
                    result = self.detector_results[detector_id]
                    symmetry_axis = result['fit_params'][1]
                    r_squared = result['r_squared']
                    rmse = result['rmse']
                    
                    # Create a colored square for this detector
                    color = cmap(norm(symmetry_axis))
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=color,
                                              edgecolor='black', linewidth=2))
                    
                    # Determine text color based on background
                    text_color = 'black' if abs(symmetry_axis) < 0.5 * vmax_abs else 'white'
                    
                    # Add text with symmetry axis value
                    ax.text(0.5, 0.65, f'{symmetry_axis:.4f}',
                           ha='center', va='center', fontweight='bold',
                           color=text_color)
                    
                    # Add detector ID at top
                    ax.text(0.5, 0.85, f'Det {detector_id}',
                           ha='center', va='center', fontweight='bold',
                           color=text_color)
                    
                    # Add R² and RMSE at bottom
                    ax.text(0.5, 0.35, f'R²={r_squared:.3f}',
                           ha='center', va='center', color=text_color)
                    ax.text(0.5, 0.15, f'RMSE={rmse:.2f}',
                           ha='center', va='center', color=text_color)
                else:
                    # No data for this detector
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='lightgray',
                                              edgecolor='black', linewidth=2))
                    ax.text(0.5, 0.6, f'Det {detector_id}',
                           ha='center', va='center', fontweight='bold',
                           color='gray')
                    ax.text(0.5, 0.4, 'No Data',
                           ha='center', va='center', color='gray')
                
                # Remove axis
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect('equal')
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), aspect=40, pad=0.04, fraction=0.046)
        cbar.set_label(r'Defocus Offset ($\mu m$)')
        
        # Add zero line to colorbar
        cbar.ax.axhline(0, color='black', linestyle='-', linewidth=2)
        
        # plt.tight_layout()
        return fig
    
    def plot_linear_params_grid(self, param_type: str = 'slope', figsize: Tuple[int, int] = (16, 16)):
        """
        Create 4x4 grid visualization of linear fit parameters (slope or offset).
        
        Parameters:
            param_type: 'slope' or 'offset'
            figsize: Figure size (width, height) in inches
        """
        if self.aberration_type == 'defocus':
            print("Linear parameter grid is only applicable for trefoil aberrations!")
            return None
        
        param_idx = 0 if param_type == 'slope' else 1
        param_label = 'Slope (a)' if param_type == 'slope' else 'Offset (b)'
        
        fig, axes = plt.subplots(4, 4, figsize=figsize)
        fig.suptitle(f'{param_label} Values Across All Detectors - {self.aberration_label}',
                    fontweight='bold')
        
        # Get min and max values for consistent color scaling
        if len(self.detector_results) > 0:
            param_values_all = [
                result['fit_params'][param_idx] for result in self.detector_results.values()
            ]
            vmin = min(param_values_all)
            vmax = max(param_values_all)
            vmean = np.mean(param_values_all)
        else:
            vmin, vmax, vmean = 0, 1, 0.5
        
        # Use a diverging colormap centered on mean or 0
        if param_type == 'slope':
            # For slope, center on 1 (perfect prediction)
            vcenter = 1.0
            vmax_abs = max(abs(vmin - vcenter), abs(vmax - vcenter))
            norm = TwoSlopeNorm(vmin=vcenter - vmax_abs, vcenter=vcenter, vmax=vcenter + vmax_abs)
        else:
            # For offset, center on 0
            vmax_abs = max(abs(vmin), abs(vmax))
            norm = TwoSlopeNorm(vmin=-vmax_abs, vcenter=0, vmax=vmax_abs)
        
        cmap = plt.cm.bwr  # Blue-white-red
        
        # Iterate through the 4x4 grid
        for row in range(4):
            for col in range(4):
                detector_id = f"{row+1}{col+1}"
                ax = axes[row, col]
                
                if detector_id in self.detector_results:
                    result = self.detector_results[detector_id]
                    param_value = result['fit_params'][param_idx]
                    r_squared = result['r_squared']
                    rmse = result['rmse']
                    
                    # Create a colored square for this detector
                    color = cmap(norm(param_value))
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=color,
                                              edgecolor='black', linewidth=2))
                    
                    # Determine text color based on background
                    if param_type == 'slope':
                        text_color = 'black' if abs(param_value - 1.0) < 0.5 * vmax_abs else 'white'
                    else:
                        text_color = 'black' if abs(param_value) < 0.5 * vmax_abs else 'white'
                    
                    # Add text with parameter value
                    ax.text(0.5, 0.65, f'{param_value:.4f}',
                           ha='center', va='center', fontweight='bold',
                           color=text_color)
                    
                    # Add detector ID at top
                    ax.text(0.5, 0.85, f'Det {detector_id}',
                           ha='center', va='center', fontweight='bold',
                           color=text_color)
                    
                    # Add R² and RMSE at bottom
                    ax.text(0.5, 0.35, f'R²={r_squared:.3f}',
                           ha='center', va='center', color=text_color)
                    ax.text(0.5, 0.15, f'RMSE={rmse:.2f}',
                           ha='center', va='center', color=text_color)
                else:
                    # No data for this detector
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='lightgray',
                                              edgecolor='black', linewidth=2))
                    ax.text(0.5, 0.6, f'Det {detector_id}',
                           ha='center', va='center', fontweight='bold',
                           color='gray')
                    ax.text(0.5, 0.4, 'No Data',
                           ha='center', va='center', color='gray')
                
                # Remove axis
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect('equal')
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), aspect=40, pad=0.04, fraction=0.046)
        cbar.set_label(param_label)
        
        # Add reference line to colorbar
        if param_type == 'slope':
            cbar.ax.axhline(1.0, color='black', linestyle='-', linewidth=2)
        else:
            cbar.ax.axhline(0, color='black', linestyle='-', linewidth=2)
        
        # plt.tight_layout()
        return fig
    
    def plot_comparison_bars(self, figsize: Tuple[int, int] = (18, 5)):
        """
        Create bar plots comparing R², RMSE, and fit parameters across detectors.
        
        Parameters:
            figsize: Figure size (width, height) in inches
        """
        if not self.detector_results:
            print("No detector results to plot!")
            return None
        
        stats = self.get_aggregate_statistics()
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        detector_ids_sorted = sorted(self.detector_results.keys())
        
        # Plot 1: R² by detector
        r_squared_sorted = [
            self.detector_results[det_id]['r_squared'] for det_id in detector_ids_sorted
        ]
        
        axes[0].bar(range(len(detector_ids_sorted)), r_squared_sorted,
                   color='steelblue', alpha=0.7)
        axes[0].set_xticks(range(len(detector_ids_sorted)))
        axes[0].set_xticklabels(detector_ids_sorted, rotation=45)
        axes[0].axhline(stats['r_squared']['mean'], color='red',
                       linestyle='--', linewidth=2, label='Mean')
        axes[0].set_ylabel('R²')
        axes[0].set_xlabel('Detector ID')
        axes[0].set_title('R² by Detector', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Plot 2: RMSE by detector
        rmse_sorted = [
            self.detector_results[det_id]['rmse'] for det_id in detector_ids_sorted
        ]
        
        axes[1].bar(range(len(detector_ids_sorted)), rmse_sorted,
                   color='coral', alpha=0.7)
        axes[1].set_xticks(range(len(detector_ids_sorted)))
        axes[1].set_xticklabels(detector_ids_sorted, rotation=45)
        axes[1].axhline(stats['rmse']['mean'], color='red',
                       linestyle='--', linewidth=2, label='Mean')
        axes[1].set_ylabel('RMSE')
        axes[1].set_xlabel('Detector ID')
        axes[1].set_title('RMSE by Detector', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Fit parameter by detector (symmetry axis for defocus, slope for trefoils)
        if self.aberration_type == 'defocus':
            param_sorted = [
                self.detector_results[det_id]['fit_params'][1] for det_id in detector_ids_sorted
            ]
            param_label = 'Symmetry Axis'
            param_mean = stats['symmetry_axis']['mean']
        else:
            param_sorted = [
                self.detector_results[det_id]['fit_params'][0] for det_id in detector_ids_sorted
            ]
            param_label = 'Slope'
            param_mean = stats['slope']['mean']
        
        axes[2].bar(range(len(detector_ids_sorted)), param_sorted,
                   color='green', alpha=0.7)
        axes[2].set_xticks(range(len(detector_ids_sorted)))
        axes[2].set_xticklabels(detector_ids_sorted, rotation=45)
        axes[2].axhline(param_mean, color='red',
                       linestyle='--', linewidth=2, label='Mean')
        axes[2].set_ylabel(param_label)
        axes[2].set_xlabel('Detector ID')
        axes[2].set_title(f'{param_label} by Detector', fontweight='bold')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3, axis='y')
        
        # plt.tight_layout()
        return fig
