"""
Tools for computing Encircled Energy (EE) metrics for PSFs.

This module provides classes and functions for:
- Computing EE50 (radius containing 50% of total energy) for star crops
- Handling off-center stars through various centroid detection methods
- Supporting multiple EE computation methods (aperture photometry, cumulative radial profile)
- Analyzing EE metrics across detectors and defocus values
- Detecting and correcting parasite (contaminating) sources in star crops
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Callable
from scipy.ndimage import center_of_mass, binary_dilation, label
from scipy.optimize import brentq
from pathlib import Path

try:
    from photutils.profiles import RadialProfile
    PHOTUTILS_AVAILABLE = True
except ImportError:
    PHOTUTILS_AVAILABLE = False
    RadialProfile = None


class ParasiteDetector:
    """
    Detects and corrects parasite (contaminating) sources in star crops.
    
    Methods for detection:
    - Peak detection: Find secondary peaks away from main star
    - Asymmetry analysis: Detect significant asymmetry in flux distribution
    - Threshold-based: Identify bright pixels far from center
    
    Methods for correction:
    - Masking: Mask parasite regions
    - Interpolation: Replace parasite regions with interpolated values
    - Median filtering: Apply median filter to parasite regions
    """
    
    @staticmethod
    def detect_multiple_peaks(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        min_separation: float = 5.0,
        threshold_factor: float = 0.3,
        background: Optional[float] = None
    ) -> List[Tuple[float, float, float]]:
        """
        Detect multiple peaks in star crop that could be parasite sources.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) position of main star centroid
            min_separation: Minimum distance from main star (pixels)
            threshold_factor: Peak must be > threshold_factor * max_value
            background: Background level (auto-estimated if None)
            
        Returns:
            List of (y, x, intensity) tuples for detected peaks
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        max_val = data.max()
        threshold = threshold_factor * max_val
        
        # Find all local maxima above threshold
        from scipy.ndimage import maximum_filter
        footprint = np.ones((3, 3))
        local_max = maximum_filter(data, footprint=footprint)
        peak_mask = (data == local_max) & (data > threshold)
        
        # Get peak coordinates
        peak_coords = np.argwhere(peak_mask)
        
        parasites = []
        y_c, x_c = centroid
        
        for y, x in peak_coords:
            dist = np.sqrt((y - y_c)**2 + (x - x_c)**2)
            if dist >= min_separation:
                parasites.append((float(y), float(x), float(data[y, x])))
        
        return parasites
    
    @staticmethod
    def compute_asymmetry_score(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        background: Optional[float] = None
    ) -> float:
        """
        Compute asymmetry score for star crop.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) position of main star centroid
            background: Background level (auto-estimated if None)
            
        Returns:
            Asymmetry score (0 = symmetric, 1 = highly asymmetric)
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        y_c, x_c = centroid
        ny, nx = data.shape
        
        # Create coordinate grids
        y, x = np.ogrid[:ny, :nx]
        
        # Compute 180-degree rotated version around centroid
        # This is approximate - shift to center, flip, shift back
        data_shifted = np.roll(np.roll(data, int(ny/2 - y_c), axis=0), int(nx/2 - x_c), axis=1)
        data_rotated = np.flip(np.flip(data_shifted, axis=0), axis=1)
        data_rotated = np.roll(np.roll(data_rotated, -int(ny/2 - y_c), axis=0), -int(nx/2 - x_c), axis=1)
        
        # Compute asymmetry as normalized absolute difference
        diff = np.abs(data - data_rotated)
        total = data + data_rotated
        
        # Avoid division by zero
        mask = total > 0
        if mask.sum() == 0:
            return 0.0
        
        asymmetry = np.sum(diff[mask]) / np.sum(total[mask])
        return float(asymmetry)
    
    @staticmethod
    def detect_parasite_by_threshold(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        min_distance: float = 8.0,
        threshold_percentile: float = 90.0,
        background: Optional[float] = None
    ) -> np.ndarray:
        """
        Detect parasite regions using threshold-based approach.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) position of main star centroid
            min_distance: Minimum distance from center to consider as parasite (pixels)
            threshold_percentile: Percentile threshold for bright pixels
            background: Background level (auto-estimated if None)
            
        Returns:
            Binary mask where True indicates parasite regions
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        ny, nx = data.shape
        y_c, x_c = centroid
        
        # Create distance map from centroid
        y, x = np.ogrid[:ny, :nx]
        dist_map = np.sqrt((y - y_c)**2 + (x - x_c)**2)
        
        # Threshold for bright pixels
        threshold = np.percentile(data[data > 0], threshold_percentile) if (data > 0).any() else 0
        
        # Parasite mask: bright pixels far from center
        parasite_mask = (data > threshold) & (dist_map > min_distance)
        
        # Dilate to include surrounding pixels
        parasite_mask = binary_dilation(parasite_mask, iterations=2)
        
        return parasite_mask
    
    @staticmethod
    def mask_parasites(
        star_crop: np.ndarray,
        parasite_mask: np.ndarray,
        fill_value: Optional[float] = None
    ) -> np.ndarray:
        """
        Mask parasite regions in star crop.
        
        Parameters:
            star_crop: 2D array of pixel values
            parasite_mask: Binary mask of parasite regions
            fill_value: Value to fill masked regions (median if None)
            
        Returns:
            Corrected star crop with parasites masked
        """
        corrected = star_crop.copy()
        
        if fill_value is None:
            # Use median of non-parasite regions
            fill_value = np.median(star_crop[~parasite_mask])
        
        corrected[parasite_mask] = fill_value
        
        return corrected
    
    @staticmethod
    def interpolate_parasites(
        star_crop: np.ndarray,
        parasite_mask: np.ndarray,
        method: str = 'nearest'
    ) -> np.ndarray:
        """
        Interpolate parasite regions using nearby valid pixels.
        
        Parameters:
            star_crop: 2D array of pixel values
            parasite_mask: Binary mask of parasite regions
            method: Interpolation method ('nearest', 'linear')
            
        Returns:
            Corrected star crop with parasites interpolated
        """
        from scipy.interpolate import griddata
        
        corrected = star_crop.copy()
        ny, nx = star_crop.shape
        
        # Get coordinates of valid and invalid pixels
        y, x = np.mgrid[:ny, :nx]
        valid_mask = ~parasite_mask
        
        if not valid_mask.any():
            return corrected
        
        valid_points = np.column_stack((y[valid_mask], x[valid_mask]))
        valid_values = star_crop[valid_mask]
        
        parasite_points = np.column_stack((y[parasite_mask], x[parasite_mask]))
        
        if len(parasite_points) == 0:
            return corrected
        
        # Interpolate
        interpolated = griddata(
            valid_points,
            valid_values,
            parasite_points,
            method=method,
            fill_value=np.median(valid_values)
        )
        
        corrected[parasite_mask] = interpolated
        
        return corrected
    
    @staticmethod
    def median_filter_parasites(
        star_crop: np.ndarray,
        parasite_mask: np.ndarray,
        filter_size: int = 5
    ) -> np.ndarray:
        """
        Apply median filter to parasite regions.
        
        Parameters:
            star_crop: 2D array of pixel values
            parasite_mask: Binary mask of parasite regions
            filter_size: Size of median filter kernel
            
        Returns:
            Corrected star crop with parasites filtered
        """
        from scipy.ndimage import median_filter
        
        corrected = star_crop.copy()
        
        # Apply median filter
        filtered = median_filter(star_crop, size=filter_size)
        
        # Replace only parasite regions
        corrected[parasite_mask] = filtered[parasite_mask]
        
        return corrected
    
    @staticmethod
    def has_parasite(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        method: str = 'combined',
        **kwargs
    ) -> Tuple[bool, Dict]:
        """
        Check if star crop has parasite sources.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) position of main star centroid
            method: Detection method ('peaks', 'asymmetry', 'threshold', 'combined')
            **kwargs: Additional parameters for detection methods
            
        Returns:
            (has_parasite, details) where details contains detection information
        """
        details = {}
        
        if method in ['peaks', 'combined']:
            parasites = ParasiteDetector.detect_multiple_peaks(
                star_crop, centroid, **kwargs
            )
            details['parasites'] = parasites
            details['n_parasites'] = len(parasites)
            
        if method in ['asymmetry', 'combined']:
            asymmetry = ParasiteDetector.compute_asymmetry_score(
                star_crop, centroid
            )
            details['asymmetry'] = asymmetry
            
        if method in ['threshold', 'combined']:
            mask = ParasiteDetector.detect_parasite_by_threshold(
                star_crop, centroid, **kwargs
            )
            details['parasite_mask'] = mask
            details['parasite_fraction'] = mask.sum() / mask.size
        
        # Decision logic
        has_parasite = False
        
        if method == 'peaks':
            has_parasite = details.get('n_parasites', 0) > 0
        elif method == 'asymmetry':
            asymmetry_threshold = kwargs.get('asymmetry_threshold', 0.15)
            has_parasite = details.get('asymmetry', 0) > asymmetry_threshold
        elif method == 'threshold':
            fraction_threshold = kwargs.get('fraction_threshold', 0.02)
            has_parasite = details.get('parasite_fraction', 0) > fraction_threshold
        elif method == 'combined':
            # Combined: any of the methods indicates parasite
            has_peaks = details.get('n_parasites', 0) > 0
            asymmetry_threshold = kwargs.get('asymmetry_threshold', 0.15)
            has_asymmetry = details.get('asymmetry', 0) > asymmetry_threshold
            fraction_threshold = kwargs.get('fraction_threshold', 0.02)
            has_threshold = details.get('parasite_fraction', 0) > fraction_threshold
            
            has_parasite = has_peaks or has_asymmetry or has_threshold
        
        return has_parasite, details


class PSFCentroidEstimator:
    """
    Estimates the centroid of a PSF in a star crop using various methods.
    
    Methods:
    - 'center_of_mass': Weighted centroid using all pixels
    - 'peak': Position of maximum pixel value
    - 'gaussian_fit': Fit 2D Gaussian (requires scipy)
    - 'windowed_centroid': Center of mass within window around peak
    """
    
    @staticmethod
    def center_of_mass_method(star_crop: np.ndarray, background: Optional[float] = None) -> Tuple[float, float]:
        """
        Compute centroid using center of mass.
        
        Parameters:
            star_crop: 2D array of pixel values
            background: Background level to subtract (auto-estimated if None)
            
        Returns:
            (y_centroid, x_centroid) in pixel coordinates
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        if data.sum() == 0:
            # Fallback to geometric center
            return star_crop.shape[0] / 2, star_crop.shape[1] / 2
        
        return center_of_mass(data)
    
    @staticmethod
    def peak_method(star_crop: np.ndarray) -> Tuple[float, float]:
        """
        Find position of peak pixel.
        
        Parameters:
            star_crop: 2D array of pixel values
            
        Returns:
            (y_peak, x_peak) in pixel coordinates
        """
        peak_idx = np.unravel_index(np.argmax(star_crop), star_crop.shape)
        return float(peak_idx[0]), float(peak_idx[1])
    
    @staticmethod
    def windowed_centroid_method(
        star_crop: np.ndarray,
        window_size: int = 11,
        background: Optional[float] = None
    ) -> Tuple[float, float]:
        """
        Compute center of mass within a window around the peak.
        
        Parameters:
            star_crop: 2D array of pixel values
            window_size: Size of window around peak (pixels)
            background: Background level to subtract (auto-estimated if None)
            
        Returns:
            (y_centroid, x_centroid) in pixel coordinates
        """
        # Find peak
        y_peak, x_peak = PSFCentroidEstimator.peak_method(star_crop)
        
        # Define window
        half_window = window_size // 2
        y_min = max(0, int(y_peak - half_window))
        y_max = min(star_crop.shape[0], int(y_peak + half_window + 1))
        x_min = max(0, int(x_peak - half_window))
        x_max = min(star_crop.shape[1], int(x_peak + half_window + 1))
        
        # Extract window
        window = star_crop[y_min:y_max, x_min:x_max]
        
        # Compute centroid in window
        if background is None:
            background = np.percentile(window, 10)
        
        data = window - background
        data[data < 0] = 0
        
        if data.sum() == 0:
            return y_peak, x_peak
        
        y_com, x_com = center_of_mass(data)
        
        # Convert back to full image coordinates
        return y_min + y_com, x_min + x_com
    
    @staticmethod
    def gaussian_fit_method(star_crop: np.ndarray) -> Tuple[float, float]:
        """
        Fit 2D Gaussian to estimate centroid (requires scipy).
        
        Parameters:
            star_crop: 2D array of pixel values
            
        Returns:
            (y_centroid, x_centroid) in pixel coordinates
        """
        try:
            from scipy.optimize import curve_fit
            
            # Create coordinate grids
            y, x = np.mgrid[0:star_crop.shape[0], 0:star_crop.shape[1]]
            
            # Initial guess from peak
            y0, x0 = PSFCentroidEstimator.peak_method(star_crop)
            amplitude = star_crop.max() - star_crop.min()
            background = np.percentile(star_crop, 10)
            sigma = 2.0
            
            # 2D Gaussian function
            def gaussian_2d(coords, amplitude, x0, y0, sigma_x, sigma_y, background):
                y, x = coords
                gauss = amplitude * np.exp(-(
                    ((x - x0)**2 / (2 * sigma_x**2)) + 
                    ((y - y0)**2 / (2 * sigma_y**2))
                ))
                return gauss + background
            
            # Flatten data for fitting
            coords = (y.ravel(), x.ravel())
            data_flat = star_crop.ravel()
            
            # Fit
            popt, _ = curve_fit(
                gaussian_2d,
                coords,
                data_flat,
                p0=[amplitude, x0, y0, sigma, sigma, background],
                maxfev=1000
            )
            
            return popt[2], popt[1]  # y0, x0
            
        except Exception:
            # Fallback to peak method
            return PSFCentroidEstimator.peak_method(star_crop)
    
    @staticmethod
    def get_centroid(
        star_crop: np.ndarray,
        method: str = 'windowed_centroid',
        **kwargs
    ) -> Tuple[float, float]:
        """
        Compute centroid using specified method.
        
        Parameters:
            star_crop: 2D array of pixel values
            method: One of 'center_of_mass', 'peak', 'windowed_centroid', 'gaussian_fit'
            **kwargs: Additional arguments for the method
            
        Returns:
            (y_centroid, x_centroid) in pixel coordinates
        """
        methods = {
            'center_of_mass': PSFCentroidEstimator.center_of_mass_method,
            'peak': PSFCentroidEstimator.peak_method,
            'windowed_centroid': PSFCentroidEstimator.windowed_centroid_method,
            'gaussian_fit': PSFCentroidEstimator.gaussian_fit_method
        }
        
        if method not in methods:
            raise ValueError(f"Unknown method '{method}'. Choose from: {list(methods.keys())}")
        
        return methods[method](star_crop, **kwargs)


class EE50Calculator:
    """
    Computes EE50 (Encircled Energy at 50%) for PSFs.
    
    The EE50 is the radius of the circle (centered on the PSF centroid) that
    contains 50% of the total flux.
    """
    
    @staticmethod
    def compute_radial_profile(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        background: Optional[float] = None,
        max_radius: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute cumulative radial profile.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) centroid position
            background: Background level to subtract (auto-estimated if None)
            max_radius: Maximum radius to compute (full image diagonal if None)
            
        Returns:
            (radii, cumulative_flux) arrays
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        # Create coordinate grids
        y, x = np.mgrid[0:star_crop.shape[0], 0:star_crop.shape[1]]
        
        # Compute distances from centroid
        distances = np.sqrt((y - centroid[0])**2 + (x - centroid[1])**2)
        
        if max_radius is None:
            max_radius = np.sqrt(star_crop.shape[0]**2 + star_crop.shape[1]**2) / 2
        
        # Sort pixels by distance
        sorted_indices = np.argsort(distances.ravel())
        sorted_distances = distances.ravel()[sorted_indices]
        sorted_flux = data.ravel()[sorted_indices]
        
        # Cumulative flux
        cumulative_flux = np.cumsum(sorted_flux)
        
        # Normalize to total flux
        total_flux = cumulative_flux[-1]
        if total_flux > 0:
            cumulative_flux = cumulative_flux / total_flux
        
        return sorted_distances, cumulative_flux
    
    @staticmethod
    def compute_ee50_from_profile(
        radii: np.ndarray,
        cumulative_flux: np.ndarray
    ) -> float:
        """
        Find radius at which cumulative flux reaches 50%.
        
        Parameters:
            radii: Array of radii (sorted)
            cumulative_flux: Array of normalized cumulative flux (0-1)
            
        Returns:
            EE50 radius in pixels
        """
        if len(radii) == 0 or cumulative_flux[-1] < 0.5:
            return np.nan
        
        # Find where cumulative flux crosses 0.5
        idx = np.searchsorted(cumulative_flux, 0.5)
        
        if idx == 0:
            return radii[0]
        elif idx >= len(radii):
            return radii[-1]
        else:
            # Linear interpolation
            r1, r2 = radii[idx-1], radii[idx]
            f1, f2 = cumulative_flux[idx-1], cumulative_flux[idx]
            ee50 = r1 + (r2 - r1) * (0.5 - f1) / (f2 - f1)
            return ee50
    
    @staticmethod
    def compute_ee50_aperture(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        background: Optional[float] = None,
        radii_range: Tuple[float, float] = (0.5, 50.0),
        tolerance: float = 1e-6
    ) -> float:
        """
        Compute EE50 using binary search on aperture radii.
        
        This method is more accurate but slower than the profile method.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) centroid position
            background: Background level to subtract (auto-estimated if None)
            radii_range: (min_radius, max_radius) for search
            tolerance: Convergence tolerance
            
        Returns:
            EE50 radius in pixels
        """
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        total_flux = data.sum()
        if total_flux == 0:
            return np.nan
        
        # Create coordinate grids
        y, x = np.mgrid[0:star_crop.shape[0], 0:star_crop.shape[1]]
        distances = np.sqrt((y - centroid[0])**2 + (x - centroid[1])**2)
        
        def flux_in_aperture(radius):
            """Compute fraction of flux within radius"""
            mask = distances <= radius
            return data[mask].sum() / total_flux - 0.5
        
        try:
            # Use Brent's method to find root
            ee50 = brentq(flux_in_aperture, radii_range[0], radii_range[1], xtol=tolerance)
            return ee50
        except ValueError:
            # If root not found in range, return NaN
            return np.nan
    
    @staticmethod
    def compute_ee50_photutils(
        star_crop: np.ndarray,
        centroid: Tuple[float, float],
        background: Optional[float] = None,
        radii: Optional[np.ndarray] = None,
        **kwargs
    ) -> float:
        """
        Compute EE50 using photutils RadialProfile.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) centroid position
            background: Background level to subtract (auto-estimated if None)
            radii: 1D array of radii defining bin edges (auto-generated if None)
            **kwargs: Additional arguments for RadialProfile (e.g., method, subpixels)
            
        Returns:
            EE50 radius in pixels
        """
        if not PHOTUTILS_AVAILABLE:
            raise ImportError("photutils is required for this method. Install with: pip install photutils")
        
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        
        total_flux = data.sum()
        if total_flux == 0:
            return np.nan
        
        # Create radial profile using photutils
        # Note: photutils uses (x, y) order for centroid, not (y, x)
        xc, yc = centroid[1], centroid[0]
        
        # If no radii specified, create default bins
        if radii is None:
            max_radius = min(star_crop.shape) / 2
            radii = np.linspace(0, max_radius, 100)
        
        try:
            # Create RadialProfile object
            # RadialProfile(data, xycen, radii, error=None, mask=None, method='exact', subpixels=5)
            profile = RadialProfile(data, (xc, yc), radii, **kwargs)
            
            # Get cumulative flux normalized to total
            # profile.profile contains the mean surface brightness in each annulus
            # profile.area contains the area of each annulus
            cumulative_flux = np.cumsum(profile.profile * profile.area)
            cumulative_fraction = cumulative_flux / total_flux
            
            # Find radius where cumulative fraction reaches 0.5
            if cumulative_fraction[-1] < 0.5:
                return np.nan
            
            idx = np.searchsorted(cumulative_fraction, 0.5)
            
            if idx == 0:
                return profile.radius[0]
            elif idx >= len(profile.radius):
                return profile.radius[-1]
            else:
                # Linear interpolation
                r1, r2 = profile.radius[idx-1], profile.radius[idx]
                f1, f2 = cumulative_fraction[idx-1], cumulative_fraction[idx]
                ee50 = r1 + (r2 - r1) * (0.5 - f1) / (f2 - f1)
                return ee50
                
        except Exception as e:
            # If photutils fails, return NaN
            print(f"Warning: photutils RadialProfile failed: {e}")
            return np.nan
    
    @staticmethod
    def compute_ee50(
        star_crop: np.ndarray,
        centroid: Optional[Tuple[float, float]] = None,
        centroid_method: str = 'windowed_centroid',
        ee_method: str = 'profile',
        background: Optional[float] = None,
        **kwargs
    ) -> Dict[str, float]:
        """
        Compute EE50 with automatic centroid estimation.
        
        Parameters:
            star_crop: 2D array of pixel values
            centroid: (y, x) centroid position (auto-estimated if None)
            centroid_method: Method for centroid estimation
            ee_method: Method for EE50 computation ('profile', 'aperture' or 'photutils')
            background: Background level to subtract (auto-estimated if None)
            **kwargs: Additional arguments for methods
            
        Returns:
            Dictionary with 'ee50', 'centroid_y', 'centroid_x', 'total_flux'
        """
        # Estimate centroid if not provided
        if centroid is None:
            centroid = PSFCentroidEstimator.get_centroid(
                star_crop, method=centroid_method, **kwargs
            )
        
        # Estimate background if not provided
        if background is None:
            background = np.percentile(star_crop, 10)
        
        data = star_crop - background
        data[data < 0] = 0
        total_flux = data.sum()
        
        # Compute EE50
        if ee_method == 'profile':
            radii, cumulative_flux = EE50Calculator.compute_radial_profile(
                star_crop, centroid, background
            )
            ee50 = EE50Calculator.compute_ee50_from_profile(radii, cumulative_flux)
        elif ee_method == 'aperture':
            ee50 = EE50Calculator.compute_ee50_aperture(
                star_crop, centroid, background, **kwargs
            )
        elif ee_method == 'photutils' and PHOTUTILS_AVAILABLE:
            ee50 = EE50Calculator.compute_ee50_photutils(
                star_crop, centroid, background, **kwargs
            )
        else:
            raise ValueError(f"Unknown ee_method '{ee_method}'. Choose 'profile', 'aperture' or 'photutils'.")
        
        return {
            'ee50': ee50,
            'centroid_y': centroid[0],
            'centroid_x': centroid[1],
            'total_flux': total_flux,
            'background': background
        }


class DetectorEE50Analyzer:
    """
    Analyzes EE50 metrics across detectors and defocus values.
    
    Similar structure to DetectorAberrationAnalyzer but for EE50 analysis.
    """
    
    def __init__(
        self,
        type_focus: str,
        dict_conditions: Optional[Dict[str, any]] = None,
        base_path: Optional[str] = None,
        centroid_method: str = 'windowed_centroid',
        ee_method: str = 'profile',
        filter_saturated: bool = True,
        filter_multiple_sources: bool = True
    ):
        """
        Initialize the EE50 analyzer.
        
        Parameters:
            type_focus: Type of focus data ('focus' or 'finefocus')
            dict_conditions: Dictionary of conditions for filtering sources
            base_path: Base path for data files (auto-detected if None)
            centroid_method: Method for centroid estimation
            ee_method: Method for EE50 computation
            filter_saturated: If True, exclude saturated crops
            filter_multiple_sources: If True, exclude crops with multiple sources
        """
        self.type_focus = type_focus
        self.dict_conditions = dict_conditions if dict_conditions is not None else {}
        self.centroid_method = centroid_method
        self.ee_method = ee_method
        self.filter_saturated = filter_saturated
        self.filter_multiple_sources = filter_multiple_sources
        
        if base_path is None:
            from .config import code_path
            self.base_path = Path(code_path)
        else:
            self.base_path = Path(base_path)
        
        self.detector_results: Dict[str, Dict] = {}
        
        # Import dfs for defocus lookup
        from .general_tools import dfs
        self.df_index = dfs['full'][type_focus]
    
    @staticmethod
    def get_all_detector_ids() -> List[str]:
        """Get all 16 detector IDs in 4x4 grid."""
        return [f"{row+1}{col+1}" for row in range(4) for col in range(4)]
    
    def compute_ee50_for_crop(
        self,
        star_crop: np.ndarray,
        **kwargs
    ) -> Dict[str, float]:
        """
        Compute EE50 for a single star crop.
        
        Parameters:
            star_crop: 2D array of pixel values
            **kwargs: Additional arguments for EE50Calculator.compute_ee50
            
        Returns:
            Dictionary with EE50 metrics
        """
        return EE50Calculator.compute_ee50(
            star_crop,
            centroid_method=self.centroid_method,
            ee_method=self.ee_method,
            **kwargs
        )
    
    def process_detector(
        self,
        detector_id: str,
        master_table: pd.DataFrame,
        verbose: bool = True
    ) -> Optional[Dict]:
        """
        Process a single detector's data.
        
        Parameters:
            detector_id: Detector ID (e.g., '11', '23')
            master_table: Master table with extended format (one row per crop)
            verbose: Whether to print progress messages
            
        Returns:
            Dictionary with analysis results or None if processing failed
        """
        try:
            if verbose:
                print(f"\nProcessing detector {detector_id}...")
            
            
            # Add defocus column
            master_table['defocus'] = master_table['test_id'].map(
                self.df_index.groupby('test_id')['defocus'].first().to_dict()
            )
            
            # Apply filtering conditions using MasterTableBuilder.filter_conditions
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
                    print(f"  ⚠️  No data after filtering for detector {detector_id}")
                return None
            
            master_table = master_table_filtered
            
            # Compute EE50 for each crop
            ee50_results = []
            for idx, row in master_table.iterrows():
                star_crop = row['star_crop']
                if star_crop is None or star_crop.size == 0:
                    continue
                
                try:
                    result = self.compute_ee50_for_crop(star_crop)
                    result['defocus'] = row['defocus']
                    result['source_id'] = row['source_id']
                    result['test_id'] = row['test_id']
                    ee50_results.append(result)
                except Exception as e:
                    if verbose:
                        print(f"  Warning: Failed to compute EE50 for crop at index {idx}: {e}")
                    continue
            
            if len(ee50_results) == 0:
                if verbose:
                    print(f"  No valid EE50 results for detector {detector_id}")
                return None
            
            # Create results DataFrame
            df_ee50 = pd.DataFrame(ee50_results)
            
            # Compute statistics by defocus
            stats_by_defocus = df_ee50.groupby('defocus')['ee50'].agg([
                'mean', 'std', 'median', 'min', 'max', 'count'
            ]).reset_index()
            
            if verbose:
                print(f"  Computed EE50 for {len(df_ee50)} crops")
                print(f"  Mean EE50: {df_ee50['ee50'].mean():.2f} ± {df_ee50['ee50'].std():.2f} pixels")
            
            return {
                'detector_id': detector_id,
                'df_ee50': df_ee50,
                'stats_by_defocus': stats_by_defocus,
                'master_table_filtered': master_table,
                'n_crops': len(df_ee50),
                'n_sources': master_table['source_id'].nunique()
            }
            
        except Exception as e:
            if verbose:
                print(f"  Error processing detector {detector_id}: {e}")
            return None
    
    def process_all_detectors(
        self,
        master_table_builder,
        detector_ids: Optional[List[str]] = None,
        verbose: bool = True
    ) -> Dict[str, Dict]:
        """
        Process all detectors.
        
        Parameters:
            master_table_builder: MasterTableBuilder instance
            detector_ids: List of detector IDs to process (all if None)
            verbose: Whether to print progress messages
            
        Returns:
            Dictionary mapping detector_id to results
        """
        if detector_ids is None:
            detector_ids = self.get_all_detector_ids()
        
        if verbose:
            print(f"Processing {len(detector_ids)} detectors...")
        
        self.detector_results = {}
        
        for detector_id in detector_ids:
            master_table, _, _, _ = master_table_builder.load_table(detector_id)
            if master_table is None or len(master_table) == 0:
                if verbose:
                    print(f"No data for detector {detector_id}")
                continue
            
            result = self.process_detector(detector_id, master_table, verbose=verbose)
            if result is not None:
                self.detector_results[detector_id] = result
        
        if verbose:
            print(f"\nCompleted processing {len(self.detector_results)} detectors")
        
        return self.detector_results
    
    def get_aggregate_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute aggregate statistics across all processed detectors.
        
        Returns:
            Dictionary with statistics for EE50 metrics
        """
        if not self.detector_results:
            return {}
        
        all_ee50 = []
        for result in self.detector_results.values():
            all_ee50.extend(result['df_ee50']['ee50'].values)
        
        all_ee50 = np.array(all_ee50)
        all_ee50 = all_ee50[~np.isnan(all_ee50)]
        
        if len(all_ee50) == 0:
            return {}
        
        stats = {
            'ee50': {
                'mean': np.mean(all_ee50),
                'std': np.std(all_ee50),
                'median': np.median(all_ee50),
                'min': np.min(all_ee50),
                'max': np.max(all_ee50)
            }
        }
        
        return stats
    
    def print_summary_table(self):
        """Print a formatted summary table of all detector results."""
        print(f"\n{'='*80}")
        print("EE50 SUMMARY STATISTICS FOR ALL DETECTORS")
        print(f"{'='*80}")
        print(f"{'Detector':<10} {'N Crops':<10} {'Mean EE50':<15} {'Std EE50':<15} {'Median EE50':<15}")
        print(f"{'-'*80}")
        
        for detector_id in sorted(self.detector_results.keys()):
            result = self.detector_results[detector_id]
            df_ee50 = result['df_ee50']
            mean_ee50 = df_ee50['ee50'].mean()
            std_ee50 = df_ee50['ee50'].std()
            median_ee50 = df_ee50['ee50'].median()
            n_crops = result['n_crops']
            
            print(f"{detector_id:<10} {n_crops:<10} {mean_ee50:<15.2f} {std_ee50:<15.2f} {median_ee50:<15.2f}")
        
        print(f"{'='*80}")
    
    def print_aggregate_statistics(self):
        """Print aggregate statistics across all detectors."""
        stats = self.get_aggregate_statistics()
        
        if not stats:
            print("No statistics available")
            return
        
        print(f"\n{'='*60}")
        print("AGGREGATE EE50 STATISTICS ACROSS ALL DETECTORS")
        print(f"{'='*60}")
        
        print(f"EE50 statistics (pixels):")
        print(f"  Mean:   {stats['ee50']['mean']:.2f}")
        print(f"  Std:    {stats['ee50']['std']:.2f}")
        print(f"  Median: {stats['ee50']['median']:.2f}")
        print(f"  Min:    {stats['ee50']['min']:.2f}")
        print(f"  Max:    {stats['ee50']['max']:.2f}")
        
        print(f"{'='*60}")
