"""
Utility functions and classes for dLux optical modeling.

This module provides telescope aperture classes for creating realistic
pupil geometries for optical simulations using dLux.
"""

import numpy as np
import jax.numpy as jnp
import jax.random as jr
import dLux as dl
import dLux.utils as dlu
from . import constants as cst


class HSTAperture:
    """
    Hubble Space Telescope aperture model.
    
    Creates a realistic aperture for HST including:
    - Primary mirror (2.4m diameter)
    - Secondary mirror obscuration (0.305m diameter)
    - Four symmetric support struts at 0°, 90°, 180°, 270°
    
    Based on Tutorial copy.ipynb implementation.
    """
    
    def __init__(self, npix=512, oversample=5):
        """
        Initialize HST aperture.
        
        Parameters
        ----------
        npix : int, optional
            Number of pixels in the aperture array (default: 512)
        oversample : int, optional
            Oversampling factor for smooth edges (default: 5)
        """
        self.npix = npix
        self.diam = 2.4  # m
        self.oversample = oversample
        self.aperture = None
        
        # HST parameters
        self.primary_diameter = 2.4  # m
        self.secondary_diameter = 0.305  # 30.5 cm
        self.spider_width = 0.038  # 38 mm
        self.angles = [0, 90, 180, 270]
    
    def create_aperture(self):
        """
        Create the HST aperture with symmetric strut configuration.
        
        Returns
        -------
        array
            Binary aperture mask
        """
        # Generate a set of coordinates
        coords = dlu.pixel_coords(self.npix * self.oversample, self.diam)
        
        # Generate outer aperture
        primary = dlu.circle(coords, self.diam/2)
        
        # Generate secondary mirror occultation
        secondary = dlu.circle(coords, self.secondary_diameter/2, invert=True)
        
        # Generate spiders
        spiders = dlu.spider(coords, self.spider_width, self.angles)
        
        # Combine and downsample
        self.aperture = dlu.combine([primary, secondary, spiders], self.oversample)
        
        return self.aperture
    
    def get_aperture(self):
        """Get the aperture array."""
        if self.aperture is None:
            self.create_aperture()
        return self.aperture
    
    def get_info(self):
        """Get aperture information."""
        obscuration_ratio = 1 - self.aperture.sum() / dlu.circle(
            dlu.pixel_coords(self.npix * self.oversample, self.diam), 
            self.diam/2
        ).sum() if self.aperture is not None else None
        
        return {
            'telescope': 'HST',
            'primary_diameter': self.primary_diameter,
            'secondary_diameter': self.secondary_diameter,
            'spider_width': self.spider_width,
            'angles': self.angles,
            'npix': self.npix,
            'oversample': self.oversample,
            'obscuration_ratio': obscuration_ratio
        }


class EuclidApertureStraight:
    """
    Euclid Space Telescope aperture model with straight (symmetric) struts.
    
    Creates an aperture for the Euclid telescope including:
    - Primary mirror (1.2m diameter)
    - Secondary mirror obscuration
    - Three symmetric support struts at 0°, 120°, 240°
    
    Based on Tutorial copy.ipynb implementation (cell with symmetric spiders).
    """
    
    def __init__(self, npix=512, oversample=5, use_constants=True):
        """
        Initialize Euclid aperture with straight struts.
        
        Parameters
        ----------
        npix : int, optional
            Number of pixels in the aperture array (default: 512)
        oversample : int, optional
            Oversampling factor for smooth edges (default: 5)
        use_constants : bool, optional
            Use values from constants module (default: True)
        """
        self.npix = npix
        self.oversample = oversample
        self.aperture = None
        
        if use_constants:
            self.diam = cst.DIAMETER_PRIMARY_MIRROR  # 1.2 m
            self.m2_diam = cst.DIAMETER_SECONDARY_MIRROR
            self.spider_width = cst.STRUTS_WIDTH
        else:
            self.diam = 1.2
            self.m2_diam = 0.329
            self.spider_width = 0.012
        
        # Euclid parameters
        self.primary_diameter = self.diam
        self.secondary_diameter = self.m2_diam
        self.num_spiders = 3
        self.angles = [360//self.num_spiders*i for i in range(self.num_spiders)]
    
    def create_aperture(self):
        """
        Create the Euclid aperture with symmetric strut configuration.
        
        Returns
        -------
        array
            Binary aperture mask
        """
        # Generate a set of coordinates
        coords = dlu.pixel_coords(self.npix * self.oversample, self.diam)
        
        # Generate outer aperture
        primary = dlu.circle(coords, self.diam/2)
        
        # Generate secondary mirror occultation
        secondary = dlu.circle(coords, self.m2_diam/2, invert=True)
        
        # Generate spiders
        spiders = dlu.spider(coords, self.spider_width, self.angles)
        
        # Combine and downsample
        self.aperture = dlu.combine([primary, secondary, spiders], self.oversample)
        
        return self.aperture
    
    def get_aperture(self):
        """Get the aperture array."""
        if self.aperture is None:
            self.create_aperture()
        return self.aperture
    
    def get_info(self):
        """Get aperture information."""
        obscuration_ratio = 1 - self.aperture.sum() / dlu.circle(
            dlu.pixel_coords(self.npix * self.oversample, self.diam), 
            self.diam/2
        ).sum() if self.aperture is not None else None
        
        return {
            'telescope': 'Euclid (Straight)',
            'primary_diameter': self.primary_diameter,
            'secondary_diameter': self.secondary_diameter,
            'spider_width': self.spider_width,
            'angles': self.angles,
            'num_spiders': self.num_spiders,
            'npix': self.npix,
            'oversample': self.oversample,
            'obscuration_ratio': obscuration_ratio
        }


class EuclidAperture:
    """
    Euclid Space Telescope aperture model with asymmetric struts.
    
    Creates a realistic aperture for the Euclid telescope including:
    - Primary mirror (1.2m diameter)
    - Secondary mirror obscuration
    - Three asymmetric support struts with offsets
    
    The strut geometry includes offsets to match the real Euclid design.
    Based on Tutorial copy.ipynb implementation (cell with offset spiders).
    """
    
    def __init__(self, npix=512, oversample=5, use_constants=True):
        """
        Initialize Euclid aperture with asymmetric struts.
        
        Parameters
        ----------
        npix : int, optional
            Number of pixels in the aperture array (default: 512)
        oversample : int, optional
            Oversampling factor for smooth edges (default: 5)
        use_constants : bool, optional
            Use values from constants module (default: True)
        """
        self.npix = npix
        self.oversample = oversample
        self.aperture = None
        
        if use_constants:
            self.diam = cst.DIAMETER_PRIMARY_MIRROR  # 1.2 m
            self.m2_diam = cst.DIAMETER_SECONDARY_MIRROR
            self.spider_width = cst.STRUTS_WIDTH
        else:
            self.diam = 1.2
            self.m2_diam = 0.329
            self.spider_width = 0.012
        
        # Euclid parameters with asymmetric struts
        self.primary_diameter = self.diam
        self.secondary_diameter = self.m2_diam
        self.angles_euclid = [15, 255, 135]  # degrees
        
        # Offsets from secondary center (scaled to be more visible)
        # These need to be substantial to match the asymmetric appearance
        self.offset_y = [0.15, 0.1, -0.05]  # m (scaled from POPPY values)
        self.offset_x = [0., 0.17, -0.12]   # m (scaled from POPPY values)
    
    def spider_with_offset(self, coords, width, angle, offset_x=0, offset_y=0):
        """
        Create a spider with center offset from secondary mirror center.
        
        Parameters
        ----------
        coords : tuple
            Coordinate arrays
        width : float
            Spider width in meters
        angle : float
            Spider angle in degrees
        offset_x : float
            X-offset in meters
        offset_y : float
            Y-offset in meters
            
        Returns
        -------
        array
            Spider mask
        """
        # Shift coordinates to offset the spider attachment point
        shifted_coords = (coords[0] - offset_y, coords[1] - offset_x)
        return dlu.spider(shifted_coords, width, [angle])
    
    def create_aperture(self):
        """
        Create the Euclid aperture with asymmetric strut configuration.
        
        Returns
        -------
        array
            Binary aperture mask
        """
        # Generate a set of coordinates
        coords = dlu.pixel_coords(self.npix * self.oversample, self.diam)
        
        # Generate outer aperture
        primary = dlu.circle(coords, self.diam/2)
        
        # Generate secondary mirror occultation
        secondary = dlu.circle(coords, self.m2_diam/2, invert=True)
        
        # Create individual spiders with offsets
        spiders = [
            self.spider_with_offset(coords, self.spider_width, self.angles_euclid[i], 
                                   self.offset_x[i], self.offset_y[i]) 
            for i in range(3)
        ]
        
        # Combine and downsample
        self.aperture = dlu.combine([primary, secondary] + spiders, self.oversample)
        
        return self.aperture
    
    def get_aperture(self):
        """Get the aperture array."""
        if self.aperture is None:
            self.create_aperture()
        return self.aperture
    
    def get_info(self):
        """Get aperture information."""
        obscuration_ratio = 1 - self.aperture.sum() / dlu.circle(
            dlu.pixel_coords(self.npix * self.oversample, self.diam), 
            self.diam/2
        ).sum() if self.aperture is not None else None
        
        return {
            'telescope': 'Euclid (Asymmetric)',
            'primary_diameter': self.primary_diameter,
            'secondary_diameter': self.secondary_diameter,
            'spider_width': self.spider_width,
            'angles': self.angles_euclid,
            'offset_x': self.offset_x,
            'offset_y': self.offset_y,
            'num_spiders': 3,
            'npix': self.npix,
            'oversample': self.oversample,
            'obscuration_ratio': obscuration_ratio
        }


def plot_aperture(aperture_obj, ax=None, figsize=(5, 4), show_stats=False, 
                  title=None, cmap='gray', show_grid=True):
    """
    Plot a telescope aperture.
    
    Parameters
    ----------
    aperture_obj : HSTAperture, EuclidApertureStraight, or EuclidAperture
        Aperture object to plot
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure and axes (default: None)
    figsize : tuple, optional
        Figure size in inches if creating new figure (default: (5, 4))
    show_stats : bool, optional
        Whether to print statistics (default: True)
    title : str, optional
        Custom title. If None, uses telescope name (default: None)
    cmap : str, optional
        Colormap to use (default: 'gray')
    show_grid : bool, optional
        Whether to show grid and center lines (default: True)
        
    Returns
    -------
    fig, ax
        Matplotlib figure and axes objects (fig is None if ax was provided)
    """
    import matplotlib.pyplot as plt
    
    # Create aperture if not already done
    if aperture_obj.aperture is None:
        aperture_obj.create_aperture()
    
    aperture = aperture_obj.aperture
    info = aperture_obj.get_info()
    diam = aperture_obj.primary_diameter
    
    # Create figure if no axes provided
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    # Plot aperture
    extent = (-diam/2, diam/2, -diam/2, diam/2)
    ax.imshow(aperture, extent=extent, cmap=cmap)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    
    # Set title
    if title is None:
        title = f"{info['telescope']} aperture"
    ax.set_title(title)
    
    # Add grid and center lines if requested
    if show_grid:
        ax.grid(True, alpha=0.2, linestyle=':', color='cyan')
        ax.axhline(0, color='red', linestyle='--', linewidth=0.5, alpha=0.3)
        ax.axvline(0, color='red', linestyle='--', linewidth=0.5, alpha=0.3)
    
    # Print statistics
    if show_stats:
        print(f"\n✓ {info['telescope']} aperture created")
        print(f"  Primary diameter: {info['primary_diameter']:.3f} m")
        print(f"  Secondary diameter: {info['secondary_diameter']:.3f} m")
        if info['obscuration_ratio'] is not None:
            obscuration = info['obscuration_ratio']
            print(f"  Total obscuration: {obscuration:.3f} ({obscuration*100:.1f}%)")
        if 'spider_width' in info:
            print(f"  Spider width: {info['spider_width']*1000:.1f} mm")
        if 'angles' in info:
            print(f"  Spider angles: {[f'{a:.0f}°' for a in info['angles']]}")
        if 'offset_x' in info:
            print(f"  Offsets X: {[f'{x:.2f}' for x in info['offset_x']]} m")
            print(f"  Offsets Y: {[f'{y:.2f}' for y in info['offset_y']]} m")
    
    return fig, ax


# Convenience functions for quick access
def create_hst_aperture(npix=512, oversample=5):
    """
    Quick function to create and return an HST aperture.
    
    Parameters
    ----------
    npix : int, optional
        Number of pixels (default: 512)
    oversample : int, optional
        Oversampling factor (default: 5)
        
    Returns
    -------
    aperture : array
        Binary aperture mask
    aperture_obj : HSTAperture
        Aperture object for further use
    """
    aperture_obj = HSTAperture(npix=npix, oversample=oversample)
    aperture = aperture_obj.create_aperture()
    return aperture, aperture_obj


def create_euclid_aperture_straight(npix=512, oversample=5, use_constants=True):
    """
    Quick function to create and return a Euclid aperture with straight struts.
    
    Parameters
    ----------
    npix : int, optional
        Number of pixels (default: 512)
    oversample : int, optional
        Oversampling factor (default: 5)
    use_constants : bool, optional
        Use values from constants module (default: True)
        
    Returns
    -------
    aperture : array
        Binary aperture mask
    aperture_obj : EuclidApertureStraight
        Aperture object for further use
    """
    aperture_obj = EuclidApertureStraight(npix=npix, oversample=oversample, 
                                          use_constants=use_constants)
    aperture = aperture_obj.create_aperture()
    return aperture, aperture_obj


def create_euclid_aperture(npix=512, oversample=5, use_constants=True):
    """
    Quick function to create and return a Euclid aperture with asymmetric struts.
    
    Parameters
    ----------
    npix : int, optional
        Number of pixels (default: 512)
    oversample : int, optional
        Oversampling factor (default: 5)
    use_constants : bool, optional
        Use values from constants module (default: True)
        
    Returns
    -------
    aperture : array
        Binary aperture mask
    aperture_obj : EuclidAperture
        Aperture object for further use
    """
    aperture_obj = EuclidAperture(npix=npix, oversample=oversample, 
                                  use_constants=use_constants)
    aperture = aperture_obj.create_aperture()
    return aperture, aperture_obj


# ============================================================================
# Optical System Creation
# ============================================================================

class OpticalSystemBuilder:
    """
    Builder class for creating complete dLux optical systems with apertures,
    aberrations, and PSF modeling capabilities.
    """
    
    def __init__(self, aperture_obj, wf_npixels=512, psf_npixels=64, 
                 pixel_scale=None, use_constants=True):
        """
        Initialize optical system builder.
        
        Parameters
        ----------
        aperture_obj : HSTAperture, EuclidApertureStraight, or EuclidAperture
            Aperture object defining telescope geometry
        wf_npixels : int, optional
            Number of pixels for wavefront (default: 512)
        psf_npixels : int, optional
            Number of pixels for output PSF (default: 64)
        pixel_scale : float, optional
            PSF pixel scale in arcseconds. If None, uses constants (default: None)
        use_constants : bool, optional
            Use values from constants module (default: True)
        """
        self.aperture_obj = aperture_obj
        self.wf_npixels = wf_npixels
        self.psf_npixels = psf_npixels
        
        if pixel_scale is None and use_constants:
            self.pixel_scale = cst.DETECTOR_PIXEL_SCALE  # arcseconds
        elif pixel_scale is None:
            self.pixel_scale = 0.3  # default
        else:
            self.pixel_scale = pixel_scale
        
        # Store aperture object (will regenerate transmission at correct resolution)
        self.diameter = aperture_obj.primary_diameter
        self.optical_system = None
        self.transmission = None  # Will be set when optical system is created
        
    def create_zernike_basis(self, zernike_indexes=None, coefficients=None, 
                            random_seed=None):
        """
        Create Zernike polynomial basis for aberrations.
        
        Parameters
        ----------
        zernike_indexes : array-like, optional
            Zernike polynomial indices (default: np.arange(4, 23) - no piston/tip/tilt)
        coefficients : array-like, optional
            Zernike coefficients in meters. If None, uses zeros or random (default: None)
        random_seed : int, optional
            Random seed for generating random coefficients (default: None)
            
        Returns
        -------
        basis : array
            Zernike basis functions
        coeffs : array
            Zernike coefficients
        """
        if zernike_indexes is None:
            zernike_indexes = np.arange(4, 23)  # Common aberrations
        
        # Create coordinate grid for basis functions
        coords_basis = dlu.pixel_coords(self.wf_npixels, self.diameter)
        basis = dlu.zernike_basis(zernike_indexes, coords_basis, self.diameter)
        
        # Set coefficients
        if coefficients is not None:
            coeffs = np.array(coefficients)
        elif random_seed is not None:
            # Random coefficients scaled to reasonable wavefront error
            coeffs = 1e-7 * jr.normal(jr.PRNGKey(random_seed), zernike_indexes.shape)
        else:
            # Zero coefficients (no aberration)
            coeffs = jnp.zeros(len(zernike_indexes))
        
        return basis, coeffs, zernike_indexes
    
    def create_optical_system(self, zernike_indexes=None, coefficients=None,
                             random_seed=None, layers_list=None):
        """
        Create complete dLux AngularOpticalSystem.
        
        Parameters
        ----------
        zernike_indexes : array-like, optional
            Zernike polynomial indices
        coefficients : array-like, optional
            Zernike coefficients in meters
        random_seed : int, optional
            Random seed for random coefficients
        layers_list : list, optional
            Custom layers list. If None, creates BasisOptic layer (default: None)
            
        Returns
        -------
        optical_system : dl.AngularOpticalSystem
            Complete optical system ready for PSF modeling
        """
        if layers_list is None:
            # Regenerate transmission at wavefront resolution
            # Save original aperture settings
            original_npix = self.aperture_obj.npix
            original_oversample = self.aperture_obj.oversample
            
            # Temporarily set aperture to match wavefront pixels
            self.aperture_obj.npix = self.wf_npixels
            self.aperture_obj.oversample = 1  # No oversampling needed for wavefront
            self.aperture_obj.aperture = None  # Force regeneration
            
            # Generate transmission at correct resolution
            self.transmission = self.aperture_obj.create_aperture()
            
            # Restore original settings (in case aperture object is reused)
            self.aperture_obj.npix = original_npix
            self.aperture_obj.oversample = original_oversample
            self.aperture_obj.aperture = None  # Reset to force regeneration if used again
            
            # Create default layer with Zernike aberrations
            basis, coeffs, zernike_idx = self.create_zernike_basis(
                zernike_indexes, coefficients, random_seed
            )
            
            layers_list = [
                ('aperture', dl.layers.BasisOptic(
                    basis, 
                    self.transmission, 
                    coeffs, 
                    normalise=True
                ))
            ]
            
            self.zernike_indexes = zernike_idx
            self.coefficients = coeffs
        
        # Create optical system
        self.optical_system = dl.AngularOpticalSystem(
            self.wf_npixels,
            self.diameter,
            layers_list,
            self.psf_npixels,
            dlu.arcsec2rad(self.pixel_scale)  # Convert arcsec to radians
        )
        
        return self.optical_system
    
    def get_optical_system(self):
        """Get the optical system (creates if not exists)."""
        if self.optical_system is None:
            self.create_optical_system()
        return self.optical_system
    
    def model_psf(self, source=None, flux=1e5, wavelengths=None, 
                  add_noise=False, noise_seed=None):
        """
        Model PSF for a given source.
        
        Parameters
        ----------
        source : dl.PointSource, optional
            Source object. If None, creates default point source
        flux : float, optional
            Source flux in photons (default: 1e5)
        wavelengths : array-like, optional
            Wavelengths in meters. If None, uses single H-band wavelength
        add_noise : bool, optional
            Add Poisson noise to PSF (default: False)
        noise_seed : int, optional
            Random seed for noise generation (default: None)
            
        Returns
        -------
        psf : array
            Modeled PSF image
        """
        # Get or create optical system
        if self.optical_system is None:
            self.create_optical_system()
        
        # Create source if not provided
        if source is None:
            if wavelengths is None:
                # Default: Single H-band wavelength
                wavelengths = jnp.array([1.6e-6])  # 1600 nm
            else:
                wavelengths = jnp.array(wavelengths)
            
            source = dl.PointSource(flux=flux, wavelengths=wavelengths)
        
        # Model PSF
        psf = self.optical_system.model(source)
        
        # Add noise if requested
        if add_noise:
            if noise_seed is None:
                noise_seed = np.random.randint(0, 1000000)
            psf = jr.poisson(jr.PRNGKey(noise_seed), psf)
        
        return psf
    
    def get_wavefront_error(self):
        """
        Get the wavefront error (OPD) from the optical system.
        
        Returns
        -------
        opd : array
            Optical path difference in meters
        rms_wfe : float
            RMS wavefront error in nanometers
        """
        if self.optical_system is None:
            raise ValueError("Optical system not created. Call create_optical_system() first.")
        
        # Get OPD from aperture layer
        opd = self.optical_system.aperture.eval_basis()
        
        # Get transmission mask from optical system (not from original aperture)
        # This ensures the mask matches the OPD shape
        transmission_mask = self.optical_system.aperture.transmission
        mask = transmission_mask > 0.5
        
        # Calculate RMS WFE (excluding masked regions)
        rms_wfe = np.nanstd(opd[mask]) * 1e9  # Convert to nm
        
        return opd, rms_wfe
    
    def get_info(self):
        """Get comprehensive optical system information."""
        info = self.aperture_obj.get_info()
        info.update({
            'wf_npixels': self.wf_npixels,
            'psf_npixels': self.psf_npixels,
            'pixel_scale_arcsec': self.pixel_scale,
            'pixel_scale_rad': dlu.arcsec2rad(self.pixel_scale),
            'optical_system_created': self.optical_system is not None
        })
        
        if hasattr(self, 'zernike_indexes'):
            info['zernike_indexes'] = self.zernike_indexes
            info['num_zernikes'] = len(self.zernike_indexes)
            
        if hasattr(self, 'coefficients'):
            info['rms_coefficient'] = np.sqrt(np.mean(self.coefficients**2)) * 1e9  # nm
            info['max_coefficient'] = np.abs(self.coefficients).max() * 1e9  # nm
        
        return info


def create_optical_system(aperture_type='euclid', wf_npixels=512, psf_npixels=64,
                         pixel_scale=None, zernike_indexes=None, 
                         coefficients=None, random_seed=None, **aperture_kwargs):
    """
    Convenience function to create a complete optical system in one call.
    
    Parameters
    ----------
    aperture_type : str, optional
        Type of aperture: 'hst', 'euclid', or 'euclid_straight' (default: 'euclid')
    wf_npixels : int, optional
        Wavefront pixels (default: 512)
    psf_npixels : int, optional
        PSF output pixels (default: 64)
    pixel_scale : float, optional
        PSF pixel scale in arcseconds (default: uses constants)
    zernike_indexes : array-like, optional
        Zernike indices to use
    coefficients : array-like, optional
        Zernike coefficients in meters
    random_seed : int, optional
        Random seed for generating random coefficients
    **aperture_kwargs : dict
        Additional arguments passed to aperture constructor
        
    Returns
    -------
    optical_system : dl.AngularOpticalSystem
        Complete optical system
    builder : OpticalSystemBuilder
        Builder object for further manipulation
    """
    # Create aperture based on type
    if aperture_type.lower() == 'hst':
        aperture_obj = HSTAperture(**aperture_kwargs)
    elif aperture_type.lower() == 'euclid_straight':
        aperture_obj = EuclidApertureStraight(**aperture_kwargs)
    elif aperture_type.lower() == 'euclid':
        aperture_obj = EuclidAperture(**aperture_kwargs)
    else:
        raise ValueError(f"Unknown aperture type: {aperture_type}")
    
    # Create builder
    builder = OpticalSystemBuilder(
        aperture_obj, 
        wf_npixels=wf_npixels,
        psf_npixels=psf_npixels,
        pixel_scale=pixel_scale
    )
    
    # Create optical system
    optical_system = builder.create_optical_system(
        zernike_indexes=zernike_indexes,
        coefficients=coefficients,
        random_seed=random_seed
    )
    
    return optical_system, builder


def create_source(flux=1e5, wavelengths=None, spectrum_type='monochromatic'):
    """
    Create a point source for PSF modeling.
    
    Parameters
    ----------
    flux : float, optional
        Total flux in photons (default: 1e5)
    wavelengths : array-like, optional
        Wavelengths in meters. If None, uses defaults based on spectrum_type
    spectrum_type : str, optional
        Type of spectrum: 'monochromatic', 'h_band', 'polychromatic' (default: 'monochromatic')
        
    Returns
    -------
    source : dl.PointSource
        Point source object
    """
    if wavelengths is None:
        if spectrum_type == 'monochromatic':
            # Single H-band central wavelength
            wavelengths = jnp.array([1.6e-6])
        elif spectrum_type == 'h_band':
            # H-band (1.4 - 2.0 μm) with 5 wavelengths
            wavelengths = jnp.linspace(1.4e-6, 2.0e-6, 5)
        elif spectrum_type == 'polychromatic':
            # Broader polychromatic (1.0 - 2.0 μm)
            wavelengths = jnp.linspace(1.0e-6, 2.0e-6, 10)
        else:
            raise ValueError(f"Unknown spectrum_type: {spectrum_type}")
    else:
        wavelengths = jnp.array(wavelengths)
    
    return dl.PointSource(flux=flux, wavelengths=wavelengths)


def plot_optical_system(builder_or_optics, source=None, show_wfe=True, 
                       show_psf=True, figsize=(12, 4), add_noise=False):
    """
    Comprehensive visualization of optical system.
    
    Parameters
    ----------
    builder_or_optics : OpticalSystemBuilder or dl.AngularOpticalSystem
        Optical system or builder to visualize
    source : dl.PointSource, optional
        Source for PSF modeling (default: creates H-band source)
    show_wfe : bool, optional
        Show wavefront error plot (default: True)
    show_psf : bool, optional
        Show PSF plot (default: True)
    figsize : tuple, optional
        Figure size (default: (12, 4))
    add_noise : bool, optional
        Add Poisson noise to PSF (default: False)
        
    Returns
    -------
    fig, axes
        Matplotlib figure and axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    
    # Extract builder and optical system
    if isinstance(builder_or_optics, OpticalSystemBuilder):
        builder = builder_or_optics
        optics = builder.get_optical_system()
    else:
        optics = builder_or_optics
        builder = None
    
    # Create source if not provided
    if source is None:
        source = create_source(flux=1e5, spectrum_type='h_band')
    
    # Determine number of subplots
    n_plots = sum([show_wfe, show_psf]) + 1  # +1 for aperture
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]
    
    idx = 0
    
    # Plot aperture
    transmission = optics.aperture.transmission
    extent = (-optics.diameter/2, optics.diameter/2, 
              -optics.diameter/2, optics.diameter/2)
    axes[idx].imshow(transmission, extent=extent, cmap='gray')
    axes[idx].set_title('Aperture')
    axes[idx].set_xlabel('x (m)')
    axes[idx].set_ylabel('y (m)')
    idx += 1
    
    # Plot wavefront error
    if show_wfe:
        opd = optics.aperture.eval_basis()
        support_mask = transmission.at[transmission < 0.5].set(np.nan)
        
        cmap = plt.cm.RdBu_r.copy()
        cmap.set_bad('k', 0.5)
        
        im = axes[idx].imshow(support_mask * opd * 1e9, extent=extent, cmap=cmap)
        axes[idx].set_title('Wavefront Error')
        axes[idx].set_xlabel('x (m)')
        axes[idx].set_ylabel('y (m)')
        plt.colorbar(im, ax=axes[idx], label='nm')
        
        rms_wfe = np.nanstd(opd) * 1e9
        axes[idx].text(0.02, 0.98, f'RMS: {rms_wfe:.2f} nm',
                      transform=axes[idx].transAxes, va='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        idx += 1
    
    # Plot PSF
    if show_psf:
        psf = optics.model(source)
        if add_noise:
            psf = jr.poisson(jr.PRNGKey(42), psf)
        
        # Handle zero values for LogNorm
        psf_plot = np.maximum(psf, 1e-10)
        vmin = psf_plot[psf_plot > 0].min() if (psf_plot > 0).any() else 1e-10
        
        im = axes[idx].imshow(psf_plot, norm=LogNorm(vmin=vmin, vmax=psf_plot.max()))
        axes[idx].set_title('PSF')
        axes[idx].set_xlabel('Pixel')
        axes[idx].set_ylabel('Pixel')
        plt.colorbar(im, ax=axes[idx], label='Photons')
        
        axes[idx].text(0.02, 0.98, f'Total: {psf.sum():.0f}',
                      transform=axes[idx].transAxes, va='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    return fig, axes


def compute_psf_metrics(psf_data):
    """
    Compute standard PSF quality metrics.
    
    Parameters
    ----------
    psf_data : array
        PSF image
        
    Returns
    -------
    metrics : dict
        Dictionary of PSF metrics including FWHM, encircled energy, etc.
    """
    from scipy import ndimage
    
    # Normalize
    psf_norm = psf_data / psf_data.sum()
    
    # Center of mass
    cy, cx = ndimage.center_of_mass(psf_norm)
    
    # Peak and total flux
    peak = psf_data.max()
    total = psf_data.sum()
    
    # Create radial coordinate grid
    y, x = np.ogrid[:psf_data.shape[0], :psf_data.shape[1]]
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    # FWHM from radial profile
    r_bins = np.arange(0, psf_data.shape[0]//2, 0.5)
    radial_profile = []
    for i in range(len(r_bins)-1):
        mask = (r >= r_bins[i]) & (r < r_bins[i+1])
        if mask.sum() > 0:
            radial_profile.append(psf_norm[mask].mean())
        else:
            radial_profile.append(0)
    
    radial_profile = np.array(radial_profile)
    peak_val = radial_profile.max()
    half_max = peak_val / 2
    above_half = radial_profile > half_max
    if above_half.any():
        fwhm = 2 * ((r_bins[:-1] + r_bins[1:]) / 2)[above_half][-1]
    else:
        fwhm = np.nan
    
    # Encircled energy at various radii
    ee_radii = [1, 2, 3, 5, 10]
    encircled_energy = {}
    for radius in ee_radii:
        mask = r <= radius
        encircled_energy[f'EE_{radius}pix'] = psf_norm[mask].sum()
    
    # Strehl ratio approximation (peak / ideal peak)
    # For a perfect PSF, peak ≈ total_flux / (π * (FWHM/2)^2)
    # This is approximate!
    
    return {
        'peak': peak,
        'total_flux': total,
        'centroid_x': cx,
        'centroid_y': cy,
        'fwhm_pixels': fwhm,
        **encircled_energy
    }

