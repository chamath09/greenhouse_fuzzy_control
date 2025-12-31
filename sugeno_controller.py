"""
Takagi-Sugeno Fuzzy Controller for Greenhouse Climate Control

This module implements a Takagi-Sugeno (TS) fuzzy inference system for
controlling fan power and misting intensity in a smart greenhouse.
Uses constant outputs (zero-order Sugeno) with at least 25 rules.
"""

import numpy as np
from adaptive_logic import AdaptiveParameters


class SugenoController:
    """
    Takagi-Sugeno Fuzzy Logic Controller for greenhouse climate control.
    
    This controller uses fuzzy rules with constant (zero-order) consequents
    to determine fan power and misting intensity based on temperature and humidity.
    """
    
    def __init__(self, adaptive_params=None):
        """
        Initialize the Sugeno controller.
        
        Args:
            adaptive_params (AdaptiveParameters): Optional adaptive parameters
                                                   for membership function adjustment
        """
        self.adaptive_params = adaptive_params or AdaptiveParameters()
        self._setup_membership_functions()
        self._setup_rules()
    
    def _setup_membership_functions(self):
        """Define membership function parameters based on adaptive parameters."""
        
        # Get adapted centers
        temp_centers = self.adaptive_params.get_temperature_mf_centers()
        humidity_centers = self.adaptive_params.get_humidity_mf_centers()
        
        # Temperature membership function parameters (center, width)
        # Using Gaussian membership functions
        self.temp_mf_params = {
            'Very Cold': (temp_centers['Very Cold'], 5),
            'Cold': (temp_centers['Cold'], 6),
            'Normal': (temp_centers['Normal'], 7),
            'Warm': (temp_centers['Warm'], 6),
            'Hot': (temp_centers['Hot'], 5)
        }
        
        # Humidity membership function parameters
        self.humidity_mf_params = {
            'Very Dry': (humidity_centers['Very Dry'], 10),
            'Dry': (humidity_centers['Dry'], 12),
            'Normal': (humidity_centers['Normal'], 15),
            'Humid': (humidity_centers['Humid'], 12),
            'Very Humid': (humidity_centers['Very Humid'], 10)
        }
        
        # Temperature fuzzy set labels for iteration
        self.temp_labels = ['Very Cold', 'Cold', 'Normal', 'Warm', 'Hot']
        self.humidity_labels = ['Very Dry', 'Dry', 'Normal', 'Humid', 'Very Humid']
    
    def _gaussian_mf(self, x, center, sigma):
        """
        Calculate Gaussian membership function value.
        
        Args:
            x (float): Input value
            center (float): Center of the Gaussian
            sigma (float): Standard deviation (width)
        
        Returns:
            float: Membership degree [0, 1]
        """
        return np.exp(-0.5 * ((x - center) / sigma) ** 2)
    
    def _get_temp_membership(self, temperature):
        """
        Get membership degrees for temperature input.
        
        Args:
            temperature (float): Temperature value in Celsius
        
        Returns:
            dict: Membership degrees for each temperature fuzzy set
        """
        memberships = {}
        for label in self.temp_labels:
            center, sigma = self.temp_mf_params[label]
            memberships[label] = self._gaussian_mf(temperature, center, sigma)
        return memberships
    
    def _get_humidity_membership(self, humidity):
        """
        Get membership degrees for humidity input.
        
        Args:
            humidity (float): Humidity value in percentage
        
        Returns:
            dict: Membership degrees for each humidity fuzzy set
        """
        memberships = {}
        for label in self.humidity_labels:
            center, sigma = self.humidity_mf_params[label]
            memberships[label] = self._gaussian_mf(humidity, center, sigma)
        return memberships
    
    def _setup_rules(self):
        """
        Define Sugeno rules with constant outputs.
        
        Each rule has:
        - Antecedent: (temperature_label, humidity_label) or single label
        - Consequent: (fan_power_output, misting_intensity_output) in [0, 1]
        
        At least 25 rules are defined.
        """
        # Rules format: (temp_label, humidity_label, fan_output, mist_output)
        # Outputs are normalized to [0, 1] range
        
        self.rules = [
            # ============ Combined Temperature-Humidity Rules (25 rules) ============
            
            # Very Cold temperature combinations
            ('Very Cold', 'Very Dry', 0.0, 0.7),    # Rule 1
            ('Very Cold', 'Dry', 0.0, 0.5),         # Rule 2
            ('Very Cold', 'Normal', 0.0, 0.3),     # Rule 3
            ('Very Cold', 'Humid', 0.0, 0.1),      # Rule 4
            ('Very Cold', 'Very Humid', 0.0, 0.0), # Rule 5
            
            # Cold temperature combinations
            ('Cold', 'Very Dry', 0.05, 0.9),       # Rule 6
            ('Cold', 'Dry', 0.05, 0.7),            # Rule 7
            ('Cold', 'Normal', 0.1, 0.4),          # Rule 8
            ('Cold', 'Humid', 0.05, 0.2),          # Rule 9
            ('Cold', 'Very Humid', 0.15, 0.0),     # Rule 10
            
            # Normal temperature combinations
            ('Normal', 'Very Dry', 0.2, 1.0),      # Rule 11
            ('Normal', 'Dry', 0.25, 0.8),          # Rule 12
            ('Normal', 'Normal', 0.3, 0.3),        # Rule 13: Ideal conditions
            ('Normal', 'Humid', 0.2, 0.15),        # Rule 14
            ('Normal', 'Very Humid', 0.4, 0.0),    # Rule 15
            
            # Warm temperature combinations
            ('Warm', 'Very Dry', 0.5, 1.0),        # Rule 16
            ('Warm', 'Dry', 0.55, 0.8),            # Rule 17
            ('Warm', 'Normal', 0.6, 0.5),          # Rule 18
            ('Warm', 'Humid', 0.55, 0.3),          # Rule 19
            ('Warm', 'Very Humid', 0.7, 0.0),      # Rule 20
            
            # Hot temperature combinations
            ('Hot', 'Very Dry', 0.9, 0.8),         # Rule 21
            ('Hot', 'Dry', 0.95, 0.6),             # Rule 22
            ('Hot', 'Normal', 0.85, 0.4),          # Rule 23
            ('Hot', 'Humid', 0.8, 0.1),            # Rule 24
            ('Hot', 'Very Humid', 1.0, 0.0),       # Rule 25
            
            # ============ Additional Fine-Tuning Rules ============
            
            # Edge cases and transitions
            ('Very Cold', 'Normal', 0.0, 0.25),    # Rule 26
            ('Cold', 'Normal', 0.08, 0.35),        # Rule 27
            ('Normal', 'Normal', 0.28, 0.28),      # Rule 28: Perfect balance
            ('Warm', 'Normal', 0.58, 0.45),        # Rule 29
            ('Hot', 'Normal', 0.88, 0.35),         # Rule 30
            
            # Critical conditions - emergency responses
            ('Hot', 'Very Dry', 0.95, 0.9),        # Rule 31: Critical - max cooling & misting
            ('Very Cold', 'Very Humid', 0.02, 0.0),# Rule 32: Minimal intervention
            ('Warm', 'Very Humid', 0.75, 0.05),    # Rule 33: Ventilation priority
            ('Cold', 'Very Dry', 0.08, 0.85),      # Rule 34: Humidity priority
            ('Normal', 'Very Humid', 0.45, 0.02),  # Rule 35: Dehumidification
        ]
        
        print(f"Sugeno Controller: {len(self.rules)} rules defined")
    
    def compute(self, temperature, humidity, apply_bias=True):
        """
        Compute control outputs using Takagi-Sugeno inference.
        
        Uses weighted average defuzzification with firing strengths.
        
        Args:
            temperature (float): Current temperature in Celsius [0-50]
            humidity (float): Current humidity percentage [0-100]
            apply_bias (bool): Whether to apply growth stage bias
        
        Returns:
            tuple: (fan_power, misting_intensity) as percentages [0-100]
        """
        # Clip inputs to valid ranges
        temperature = np.clip(temperature, 0, 50)
        humidity = np.clip(humidity, 0, 100)
        
        # Get membership degrees for inputs
        temp_memberships = self._get_temp_membership(temperature)
        humidity_memberships = self._get_humidity_membership(humidity)
        
        # Calculate firing strength for each rule and accumulate outputs
        fan_numerator = 0.0
        fan_denominator = 0.0
        mist_numerator = 0.0
        mist_denominator = 0.0
        
        for rule in self.rules:
            temp_label, humidity_label, fan_output, mist_output = rule
            
            # Calculate firing strength using AND (min) operation
            temp_degree = temp_memberships[temp_label]
            humidity_degree = humidity_memberships[humidity_label]
            
            # Product t-norm for smoother response
            firing_strength = temp_degree * humidity_degree
            
            # Accumulate weighted outputs
            fan_numerator += firing_strength * fan_output
            fan_denominator += firing_strength
            mist_numerator += firing_strength * mist_output
            mist_denominator += firing_strength
        
        # Calculate weighted average (Sugeno defuzzification)
        if fan_denominator > 0:
            fan_power = (fan_numerator / fan_denominator) * 100
        else:
            fan_power = 50  # Default safe value
        
        if mist_denominator > 0:
            misting_intensity = (mist_numerator / mist_denominator) * 100
        else:
            misting_intensity = 50  # Default safe value
        
        # Apply growth stage bias if enabled
        if apply_bias:
            bias = self.adaptive_params.get_control_bias()
            fan_power = np.clip(fan_power + bias['fan_bias'], 0, 100)
            misting_intensity = np.clip(misting_intensity + bias['mist_bias'], 0, 100)
        
        return fan_power, misting_intensity
    
    def update_adaptive_params(self, plant_species=None, growth_stage=None):
        """
        Update adaptive parameters and rebuild membership functions.
        
        Args:
            plant_species (str): New plant species (optional)
            growth_stage (str): New growth stage (optional)
        """
        if plant_species:
            self.adaptive_params.set_plant_species(plant_species)
        if growth_stage:
            self.adaptive_params.set_growth_stage(growth_stage)
        
        # Rebuild membership functions with new parameters
        self._setup_membership_functions()
    
    def get_firing_strengths(self, temperature, humidity):
        """
        Get firing strengths for all rules given inputs.
        
        Args:
            temperature (float): Temperature value
            humidity (float): Humidity value
        
        Returns:
            list: Firing strengths for each rule
        """
        temp_memberships = self._get_temp_membership(temperature)
        humidity_memberships = self._get_humidity_membership(humidity)
        
        firing_strengths = []
        for rule in self.rules:
            temp_label, humidity_label, _, _ = rule
            temp_degree = temp_memberships[temp_label]
            humidity_degree = humidity_memberships[humidity_label]
            firing_strength = temp_degree * humidity_degree
            firing_strengths.append(firing_strength)
        
        return firing_strengths
    
    def get_active_rules(self, temperature, humidity, threshold=0.1):
        """
        Get rules with firing strength above threshold.
        
        Args:
            temperature (float): Temperature value
            humidity (float): Humidity value
            threshold (float): Minimum firing strength to be considered active
        
        Returns:
            list: Active rules with their firing strengths
        """
        firing_strengths = self.get_firing_strengths(temperature, humidity)
        active_rules = []
        
        for i, (rule, strength) in enumerate(zip(self.rules, firing_strengths)):
            if strength >= threshold:
                active_rules.append({
                    'rule_number': i + 1,
                    'antecedent': (rule[0], rule[1]),
                    'consequent': (rule[2], rule[3]),
                    'firing_strength': strength
                })
        
        return active_rules
    
    def get_membership_values(self, temperature, humidity):
        """
        Get membership degrees for given inputs.
        
        Args:
            temperature (float): Temperature value
            humidity (float): Humidity value
        
        Returns:
            dict: Membership degrees for each fuzzy set
        """
        return {
            'temperature': self._get_temp_membership(temperature),
            'humidity': self._get_humidity_membership(humidity)
        }


# Example usage and testing
if __name__ == "__main__":
    # Create controller with default parameters
    controller = SugenoController()
    
    # Test with various inputs
    test_cases = [
        (25, 50, "Normal conditions"),
        (40, 30, "Hot and dry"),
        (10, 80, "Cold and humid"),
        (35, 20, "Warm and very dry"),
        (5, 90, "Very cold and very humid"),
        (30, 60, "Slightly warm and humid"),
        (15, 40, "Cool and dry")
    ]
    
    print("\n=== Sugeno Controller Test Results ===\n")
    for temp, hum, description in test_cases:
        fan, mist = controller.compute(temp, hum)
        print(f"{description}:")
        print(f"  Input: Temp={temp}°C, Humidity={hum}%")
        print(f"  Output: Fan Power={fan:.1f}%, Misting={mist:.1f}%")
        
        # Show active rules
        active = controller.get_active_rules(temp, hum, threshold=0.05)
        print(f"  Active rules: {len(active)}")
        if active:
            top_rule = max(active, key=lambda x: x['firing_strength'])
            print(f"  Top rule: {top_rule['antecedent']} -> "
                  f"(fan={top_rule['consequent'][0]:.2f}, mist={top_rule['consequent'][1]:.2f})")
        print()
    
    # Test with different growth stages
    print("\n=== Testing Adaptive Parameters ===\n")
    for stage in ['Seedling', 'Vegetative', 'Flowering']:
        controller.update_adaptive_params(growth_stage=stage)
        fan, mist = controller.compute(25, 50)
        print(f"{stage} Stage @ 25°C, 50% humidity:")
        print(f"  Fan Power={fan:.1f}%, Misting={mist:.1f}%")
    
    # Compare with different plants
    print("\n=== Testing Different Plant Species ===\n")
    for plant in ['tomato', 'lettuce', 'cucumber', 'pepper', 'strawberry']:
        controller.update_adaptive_params(plant_species=plant, growth_stage='Vegetative')
        fan, mist = controller.compute(25, 50)
        print(f"{plant.capitalize()} @ 25°C, 50% humidity:")
        print(f"  Fan Power={fan:.1f}%, Misting={mist:.1f}%")
