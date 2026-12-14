"""
Fitting tools for aberration analysis.

This module provides flexible fitting classes for analyzing relationships
between true and predicted aberration values, supporting various fit types
and quality metrics.
"""

import numpy as np
from typing import Tuple, Optional, Literal, Dict, Any
from scipy.optimize import minimize
from dataclasses import dataclass


@dataclass
class FitResult:
    """
    Container for fitting results.
    
    Attributes:
        fit_params: Tuple of fitted parameters
        fit_type: Type of fit performed
        r_squared: Coefficient of determination
        rmse: Root mean squared error
        n_points: Number of data points used
        additional_info: Dictionary for fit-specific additional information
    """
    fit_params: Tuple[float, ...]
    fit_type: str
    r_squared: float
    rmse: float
    n_points: int
    additional_info: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.additional_info is None:
            self.additional_info = {}


class AberrationFitter:
    """
    Flexible fitting class for aberration analysis.
    
    Supports multiple fit types:
    - 'absolute': V-shaped absolute value function y = a * |x - x0| + b
    - 'linear': Linear function y = a * x + b
    - 'quadratic': Quadratic function y = a * x^2 + b * x + c
    - 'polynomial': Polynomial of arbitrary degree
    
    Methods compute quality metrics (R², RMSE) and provide predictions.
    """

    SUPPORTED_FIT_TYPES = ['absolute', 'linear', 'quadratic', 'polynomial', 'quad']

    def __init__(
        self,
        fit_type: Literal['absolute', 'linear', 'quadratic', 'polynomial','quad'] = 'absolute',
        polynomial_degree: int = 3,
        verbose: bool = False
    ):
        """
        Initialize the fitter.
        
        Parameters:
            fit_type: Type of fit to perform
            polynomial_degree: Degree of polynomial (only used if fit_type='polynomial')
            verbose: Whether to print detailed fitting information
        """
        if fit_type not in self.SUPPORTED_FIT_TYPES:
            raise ValueError(
                f"Invalid fit_type '{fit_type}'. "
                f"Must be one of {self.SUPPORTED_FIT_TYPES}"
            )
        
        self.fit_type = fit_type
        self.polynomial_degree = polynomial_degree
        self.verbose = verbose
    
    @staticmethod
    def _abs_value_func(params: Tuple[float, float, float], x: np.ndarray) -> np.ndarray:
        """
        Absolute value function: y = a * |x - x0| + b
        
        Parameters:
            params: Tuple of (a, x0, b) parameters
                a: slope of the V-shape
                x0: symmetry axis (vertex of the V)
                b: vertical offset
            x: Input values
            
        Returns:
            Predicted values
        """
        a, x0, b = params
        return a * np.abs(x - x0) + b
    
    @staticmethod
    def _linear_func(params: Tuple[float, float], x: np.ndarray) -> np.ndarray:
        """
        Linear function: y = a * x + b
        
        Parameters:
            params: Tuple of (a, b) parameters
                a: slope
                b: offset
            x: Input values
            
        Returns:
            Predicted values
        """
        a, b = params
        return a * x + b
    
    @staticmethod
    def _quad_func(params: Tuple[float, float, float], x: np.ndarray) -> np.ndarray:
        """
        Quadratic function: y = a * x^2 + b * x + c

        Parameters:
            params: Tuple of (a, x0, b) parameters
                a: slope of the V-shape
                x0: symmetry axis (vertex of the V)
                b: vertical offset
            x: Input values
            
        Returns:
            Predicted values
        """
        a, x0, b = params
        return a * (x - x0)**2 + b
    
    @staticmethod
    def _quadratic_func(params: Tuple[float, float, float], x: np.ndarray) -> np.ndarray:
        """
        Quadratic function: y = a * x^2 + b * x + c
        
        Parameters:
            params: Tuple of (a, b, c) parameters
            x: Input values
            
        Returns:
            Predicted values
        """
        a, b, c = params
        return a * x**2 + b * x + c
    
    @staticmethod
    def _polynomial_func(params: Tuple[float, ...], x: np.ndarray) -> np.ndarray:
        """
        Polynomial function: y = a_n * x^n + ... + a_1 * x + a_0
        
        Parameters:
            params: Tuple of coefficients (a_0, a_1, ..., a_n)
            x: Input values
            
        Returns:
            Predicted values
        """
        return np.polyval(params[::-1], x)
    
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute R² and RMSE metrics.
        
        Parameters:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Tuple of (r_squared, rmse)
        """
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        ss_res = np.sum((y_true - y_pred)**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        rmse = np.sqrt(np.mean((y_true - y_pred)**2))
        
        return r_squared, rmse
    
    def _fit_absolute(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Tuple[float, float, float], np.ndarray]:
        """
        Fit absolute value function to data.
        
        Parameters:
            x: Input values
            y: Target values
            
        Returns:
            Tuple of (fit_params, y_pred)
                fit_params: (a, x0, b)
                y_pred: Predicted values
        """
        def objective(params):
            predicted = self._abs_value_func(params, x)
            return np.sum((y - predicted)**2)
        
        # Initial guess
        x0_init = np.median(x)
        a_init = (y.max() - y.min()) / (x.max() - x.min()) if (x.max() - x.min()) > 0 else 1.0
        b_init = y.min()
        
        # Optimize
        result = minimize(objective, [a_init, x0_init, b_init], method='Nelder-Mead')
        
        if not result.success and self.verbose:
            print(f"Warning: Absolute value fit did not converge. Message: {result.message}")
        
        fit_params = tuple(result.x)
        y_pred = self._abs_value_func(fit_params, x)
        
        return fit_params, y_pred
    
    def _fit_linear(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Tuple[float, float], np.ndarray]:
        """
        Fit linear function to data.
        
        Parameters:
            x: Input values
            y: Target values
            
        Returns:
            Tuple of (fit_params, y_pred)
                fit_params: (slope, offset)
                y_pred: Predicted values
        """
        # Perform linear regression using least squares
        A = np.vstack([x, np.ones(len(x))]).T
        slope, offset = np.linalg.lstsq(A, y, rcond=None)[0]
        
        fit_params = (slope, offset)
        y_pred = self._linear_func(fit_params, x)
        
        return fit_params, y_pred
    
    def _fit_quadratic(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Tuple[float, float, float], np.ndarray]:
        """
        Fit quadratic function to data.
        
        Parameters:
            x: Input values
            y: Target values
            
        Returns:
            Tuple of (fit_params, y_pred)
                fit_params: (a, b, c)
                y_pred: Predicted values
        """
        # Perform polynomial regression using numpy
        coeffs = np.polyfit(x, y, 2)
        a, b, c = coeffs
        
        fit_params = (a, b, c)
        y_pred = self._quadratic_func(fit_params, x)
        
        return fit_params, y_pred
    
    def _fit_polynomial(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Tuple[float, ...], np.ndarray]:
        """
        Fit polynomial function to data.
        
        Parameters:
            x: Input values
            y: Target values
            
        Returns:
            Tuple of (fit_params, y_pred)
                fit_params: Tuple of polynomial coefficients
                y_pred: Predicted values
        """
        # Perform polynomial regression using numpy
        coeffs = np.polyfit(x, y, self.polynomial_degree)
        
        fit_params = tuple(coeffs)
        y_pred = np.polyval(coeffs, x)
        
        return fit_params, y_pred
    
    def _fit_quad(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Tuple[float, float, float], np.ndarray]:
        """
        Fit quadratic absolute value function to data.
        
        Parameters:
            x: Input values
            y: Target values
            
        Returns:
            Tuple of (fit_params, y_pred)
                fit_params: (a, x0, b)
                y_pred: Predicted values
        """
        def objective(params):
            predicted = self._quad_func(params, x)
            return np.sum((y - predicted)**2)
        
        # Initial guess
        x0_init = np.median(x)
        a_init = (y.max() - y.min()) / ((x.max() - x.min())**2) if (x.max() - x.min()) > 0 else 1.0
        b_init = y.min()
        
        # Optimize
        result = minimize(objective, [a_init, x0_init, b_init], method='Nelder-Mead')
        
        if not result.success and self.verbose:
            print(f"Warning: Quadratic fit did not converge. Message: {result.message}")
        
        fit_params = tuple(result.x)
        y_pred = self._quad_func(fit_params, x)
        
        return fit_params, y_pred
    
    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray
    ) -> FitResult:
        """
        Fit the specified function type to the data.
        
        Parameters:
            x: Input values (e.g., true defocus)
            y: Target values (e.g., predicted aberration)
            
        Returns:
            FitResult object containing fit parameters and quality metrics
        """
        if len(x) == 0 or len(y) == 0:
            raise ValueError("Input arrays must not be empty")
        
        if len(x) != len(y):
            raise ValueError("Input arrays must have the same length")
        
        # Perform fit based on type
        if self.fit_type == 'absolute':
            fit_params, y_pred = self._fit_absolute(x, y)
            additional_info = {'symmetry_axis': fit_params[1]}
        elif self.fit_type == 'linear':
            fit_params, y_pred = self._fit_linear(x, y)
            additional_info = {'slope': fit_params[0], 'offset': fit_params[1]}
        elif self.fit_type == 'quadratic':
            fit_params, y_pred = self._fit_quadratic(x, y)
            additional_info = {}
        elif self.fit_type == 'polynomial':
            fit_params, y_pred = self._fit_polynomial(x, y)
            additional_info = {}
        elif self.fit_type == 'quad':
            fit_params, y_pred = self._fit_quad(x, y)
            additional_info = {'symmetry_axis': fit_params[1]}
        else:
            raise ValueError(f"Unsupported fit_type: {self.fit_type}")
        
        # Compute quality metrics
        r_squared, rmse = self._compute_metrics(y, y_pred)
        
        if self.verbose:
            print(f"Fit type: {self.fit_type}")
            print(f"  Parameters: {fit_params}")
            print(f"  R²: {r_squared:.4f}, RMSE: {rmse:.4f}")
        
        return FitResult(
            fit_params=fit_params,
            fit_type=self.fit_type,
            r_squared=r_squared,
            rmse=rmse,
            n_points=len(x),
            additional_info=additional_info
        )
    
    def predict(
        self,
        x: np.ndarray,
        fit_params: Tuple[float, ...]
    ) -> np.ndarray:
        """
        Generate predictions using fitted parameters.
        
        Parameters:
            x: Input values
            fit_params: Fitted parameters from a FitResult
            
        Returns:
            Predicted values
        """
        if self.fit_type == 'absolute':
            return self._abs_value_func(fit_params, x)
        elif self.fit_type == 'linear':
            return self._linear_func(fit_params, x)
        elif self.fit_type == 'quadratic':
            return self._quadratic_func(fit_params, x)
        elif self.fit_type == 'polynomial':
            return self._polynomial_func(fit_params, x)
        elif self.fit_type == 'quad':
            return self._quad_func(fit_params, x)
        else:
            raise ValueError(f"Unsupported fit_type: {self.fit_type}")


class ScaleFitter:
    """
    Specialized fitter for computing scale factors.
    
    This class fits relationships of the form |y_true| = scale * |y_pred|
    using least squares regression through the origin.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the scale fitter.
        
        Parameters:
            verbose: Whether to print fitting details
        """
        self.verbose = verbose
    
    def compute_scale_factor(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Compute the optimal scale factor for predictions to match true values.
        
        This method fits: |y_true| = scale * |y_pred|
        using least squares regression through the origin.
        
        Parameters:
            y_true: Array of true values
            y_pred: Array of predicted values (not rescaled)
            
        Returns:
            Tuple of (scale_factor, r_squared, rmse)
        """
        if len(y_true) == 0 or len(y_pred) == 0:
            return 1.0, 0.0, 0.0
        
        # Take absolute values for fitting
        abs_true = np.abs(y_true)
        abs_pred = np.abs(y_pred)
        
        # Linear fit through origin: |true| = scale * |pred|
        # Minimize: sum((|true| - scale * |pred|)^2)
        # Solution: scale = sum(|true| * |pred|) / sum(|pred|^2)
        scale_factor = np.sum(abs_true * abs_pred) / np.sum(abs_pred**2) if np.sum(abs_pred**2) > 0 else 1.0
        
        # Compute fit quality metrics
        pred_scaled = y_pred * scale_factor
        ss_tot = np.sum((abs_true - np.mean(abs_true))**2)
        ss_res = np.sum((abs_true - np.abs(pred_scaled))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        rmse = np.sqrt(np.mean((abs_true - np.abs(pred_scaled))**2))
        
        if self.verbose:
            print(f"  Scale factor: {scale_factor:.6f}")
            print(f"  Fit R²: {r_squared:.4f}, RMSE: {rmse:.4f}")
        
        return scale_factor, r_squared, rmse
