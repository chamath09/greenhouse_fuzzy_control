"""
Adaptive Logic Module for Greenhouse Fuzzy Control System

This module handles the automatic adaptation of membership function parameters
based on plant species and growth stage. The adaptation strategy shifts
membership function centers to optimize climate control for specific conditions.
"""

import numpy as np


class AdaptiveParameters:
    """
    Manages adaptive parameters for fuzzy membership functions.
    
    This class stores optimal climate conditions for different plant species
    and growth stages, and provides methods to calculate membership function
    adjustments.
    """
    
    # Optimal temperature ranges for different plant species (in Celsius)
    PLANT_SPECIES = {
        'tomato': {
            'optimal_temp': 24,
            'temp_tolerance': 5,
            'optimal_humidity': 65,
            'humidity_tolerance': 15
        },
        'lettuce': {
            'optimal_temp': 18,
            'temp_tolerance': 4,
            'optimal_humidity': 70,
            'humidity_tolerance': 10
        },
        'pepper': {
            'optimal_temp': 26,
            'temp_tolerance': 4,
            'optimal_humidity': 60,
            'humidity_tolerance': 15
        },
        'cucumber': {
            'optimal_temp': 25,
            'temp_tolerance': 5,
            'optimal_humidity': 75,
            'humidity_tolerance': 10
        },
        'strawberry': {
            'optimal_temp': 20,
            'temp_tolerance': 4,
            'optimal_humidity': 70,
            'humidity_tolerance': 12
        }
    }
    
    # Growth stage adjustments (relative to optimal)
    GROWTH_STAGES = {
        'Seedling': {
            'temp_offset': -2,      # Seedlings prefer slightly cooler temps
            'humidity_offset': 10,   # Seedlings need higher humidity
            'sensitivity': 1.2       # More sensitive to deviations
        },
        'Vegetative': {
            'temp_offset': 0,        # Standard optimal conditions
            'humidity_offset': 0,
            'sensitivity': 1.0
        },
        'Flowering': {
            'temp_offset': 2,        # Slightly warmer for flowering
            'humidity_offset': -5,   # Lower humidity to prevent disease
            'sensitivity': 1.1
        }
    }
    
    def __init__(self, plant_species='tomato', growth_stage='Vegetative'):
        """
        Initialize adaptive parameters for a specific plant and growth stage.
        
        Args:
            plant_species (str): Type of plant being grown
            growth_stage (str): Current growth stage of the plant
        """
        self.plant_species = plant_species
        self.growth_stage = growth_stage
        self._update_parameters()
    
    def _update_parameters(self):
        """Update internal parameters based on current plant and growth stage."""
        # Get base parameters for plant species
        plant_params = self.PLANT_SPECIES.get(
            self.plant_species, 
            self.PLANT_SPECIES['tomato']
        )
        
        # Get growth stage adjustments
        stage_params = self.GROWTH_STAGES.get(
            self.growth_stage,
            self.GROWTH_STAGES['Vegetative']
        )
        
        # Calculate adjusted optimal values
        self.optimal_temp = plant_params['optimal_temp'] + stage_params['temp_offset']
        self.temp_tolerance = plant_params['temp_tolerance']
        self.optimal_humidity = plant_params['optimal_humidity'] + stage_params['humidity_offset']
        self.humidity_tolerance = plant_params['humidity_tolerance']
        self.sensitivity = stage_params['sensitivity']
    
    def set_plant_species(self, species):
        """
        Change the plant species and update parameters.
        
        Args:
            species (str): New plant species
        """
        if species in self.PLANT_SPECIES:
            self.plant_species = species
            self._update_parameters()
        else:
            raise ValueError(f"Unknown plant species: {species}")
    
    def set_growth_stage(self, stage):
        """
        Change the growth stage and update parameters.
        
        Args:
            stage (str): New growth stage
        """
        if stage in self.GROWTH_STAGES:
            self.growth_stage = stage
            self._update_parameters()
        else:
            raise ValueError(f"Unknown growth stage: {stage}")
    
    def get_temperature_mf_centers(self):
        """
        Calculate adapted membership function centers for temperature.
        
        Returns:
            dict: Dictionary with fuzzy set names and their adapted centers
        """
        # Base centers for temperature fuzzy sets
        base_centers = {
            'Very Cold': 5,
            'Cold': 12.5,
            'Normal': 25,
            'Warm': 37.5,
            'Hot': 45
        }
        
        # Calculate shift based on optimal temperature
        # Shift "Normal" center to optimal temp
        shift = self.optimal_temp - 25  # 25 is the default "Normal" center
        
        adapted_centers = {}
        for name, center in base_centers.items():
            # Apply shift with sensitivity factor
            if name == 'Normal':
                adapted_centers[name] = self.optimal_temp
            else:
                # Proportional shift for other fuzzy sets
                adapted_centers[name] = center + shift * 0.5
        
        return adapted_centers
    
    def get_humidity_mf_centers(self):
        """
        Calculate adapted membership function centers for humidity.
        
        Returns:
            dict: Dictionary with fuzzy set names and their adapted centers
        """
        # Base centers for humidity fuzzy sets
        base_centers = {
            'Very Dry': 10,
            'Dry': 30,
            'Normal': 50,
            'Humid': 70,
            'Very Humid': 90
        }
        
        # Calculate shift based on optimal humidity
        shift = self.optimal_humidity - 50  # 50 is the default "Normal" center
        
        adapted_centers = {}
        for name, center in base_centers.items():
            if name == 'Normal':
                adapted_centers[name] = self.optimal_humidity
            else:
                # Proportional shift for other fuzzy sets
                adapted_centers[name] = np.clip(center + shift * 0.3, 0, 100)
        
        return adapted_centers
    
    def get_adapted_temperature_mf_params(self):
        """
        Get full membership function parameters for temperature.
        
        Returns:
            dict: Parameters for each temperature fuzzy set (for triangular MFs)
        """
        centers = self.get_temperature_mf_centers()
        width = self.temp_tolerance * 2 / self.sensitivity
        
        params = {}
        for name, center in centers.items():
            params[name] = {
                'center': center,
                'left': max(0, center - width),
                'right': min(50, center + width)
            }
        
        return params
    
    def get_adapted_humidity_mf_params(self):
        """
        Get full membership function parameters for humidity.
        
        Returns:
            dict: Parameters for each humidity fuzzy set (for triangular MFs)
        """
        centers = self.get_humidity_mf_centers()
        width = self.humidity_tolerance / self.sensitivity
        
        params = {}
        for name, center in centers.items():
            params[name] = {
                'center': center,
                'left': max(0, center - width),
                'right': min(100, center + width)
            }
        
        return params
    
    def get_control_bias(self):
        """
        Calculate control output bias based on growth stage.
        
        Returns:
            dict: Bias values for fan_power and misting_intensity
        """
        stage_biases = {
            'Seedling': {'fan_bias': -10, 'mist_bias': 15},
            'Vegetative': {'fan_bias': 0, 'mist_bias': 0},
            'Flowering': {'fan_bias': 5, 'mist_bias': -10}
        }
        
        return stage_biases.get(self.growth_stage, {'fan_bias': 0, 'mist_bias': 0})
    
    def __repr__(self):
        return (f"AdaptiveParameters(plant={self.plant_species}, "
                f"stage={self.growth_stage}, opt_temp={self.optimal_temp}°C, "
                f"opt_humidity={self.optimal_humidity}%)")


def create_adaptive_membership_functions(universe, fuzzy_sets, adapted_params, mf_type='triangular'):
    """
    Create adapted membership functions based on adaptive parameters.
    
    Args:
        universe (np.array): Universe of discourse for the variable
        fuzzy_sets (list): List of fuzzy set names
        adapted_params (dict): Adapted parameters for each fuzzy set
        mf_type (str): Type of membership function ('triangular' or 'gaussian')
    
    Returns:
        dict: Dictionary mapping fuzzy set names to membership function arrays
    """
    membership_functions = {}
    
    for name in fuzzy_sets:
        params = adapted_params.get(name, {'center': 25, 'left': 15, 'right': 35})
        
        if mf_type == 'triangular':
            # Triangular membership function
            mf = np.zeros_like(universe, dtype=float)
            left = params['left']
            center = params['center']
            right = params['right']
            
            # Rising edge
            rising_mask = (universe >= left) & (universe <= center)
            if center != left:
                mf[rising_mask] = (universe[rising_mask] - left) / (center - left)
            
            # Falling edge
            falling_mask = (universe > center) & (universe <= right)
            if right != center:
                mf[falling_mask] = (right - universe[falling_mask]) / (right - center)
            
            membership_functions[name] = mf
            
        elif mf_type == 'gaussian':
            # Gaussian membership function
            center = params['center']
            sigma = (params['right'] - params['left']) / 4
            membership_functions[name] = np.exp(-0.5 * ((universe - center) / sigma) ** 2)
    
    return membership_functions


def adapt_rules_weights(base_rules, growth_stage, sensitivity=1.0):
    """
    Adapt rule weights based on growth stage.
    
    Args:
        base_rules (list): List of base rules with their weights
        growth_stage (str): Current growth stage
        sensitivity (float): Sensitivity factor for the growth stage
    
    Returns:
        list: Rules with adapted weights
    """
    adapted_rules = []
    
    for rule in base_rules:
        adapted_rule = rule.copy()
        # Adjust weight based on sensitivity
        if 'weight' in adapted_rule:
            adapted_rule['weight'] = min(1.0, adapted_rule['weight'] * sensitivity)
        adapted_rules.append(adapted_rule)
    
    return adapted_rules


# Example usage and testing
if __name__ == "__main__":
    # Create adaptive parameters for tomato in seedling stage
    adapter = AdaptiveParameters('tomato', 'Seedling')
    print(adapter)
    print(f"Temperature MF Centers: {adapter.get_temperature_mf_centers()}")
    print(f"Humidity MF Centers: {adapter.get_humidity_mf_centers()}")
    print(f"Control Bias: {adapter.get_control_bias()}")
    
    print("\n--- Changing to Flowering stage ---")
    adapter.set_growth_stage('Flowering')
    print(adapter)
    print(f"Temperature MF Centers: {adapter.get_temperature_mf_centers()}")
    print(f"Control Bias: {adapter.get_control_bias()}")
