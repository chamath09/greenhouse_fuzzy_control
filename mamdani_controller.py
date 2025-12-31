"""
Mamdani Fuzzy Controller for Greenhouse Climate Control

This module implements a Mamdani-type fuzzy inference system for controlling
fan power and misting intensity in a smart greenhouse environment.
Uses centroid defuzzification and at least 25 linguistic rules.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from adaptive_logic import AdaptiveParameters


class MamdaniController:
    """
    Mamdani Fuzzy Logic Controller for greenhouse climate control.
    
    This controller uses linguistic rules to determine fan power and
    misting intensity based on temperature, humidity, and growth stage inputs.
    """
    
    def __init__(self, adaptive_params=None):
        """
        Initialize the Mamdani controller with fuzzy variables and rules.
        
        Args:
            adaptive_params (AdaptiveParameters): Optional adaptive parameters
                                                   for membership function adjustment
        """
        self.adaptive_params = adaptive_params or AdaptiveParameters()
        self._setup_fuzzy_variables()
        self._setup_rules()
        self._build_control_system()
    
    def _setup_fuzzy_variables(self):
        """Define fuzzy input and output variables with membership functions."""
        
        # Get adapted parameters if available
        temp_centers = self.adaptive_params.get_temperature_mf_centers()
        humidity_centers = self.adaptive_params.get_humidity_mf_centers()
        
        # ============ INPUT VARIABLES ============
        
        # Temperature input [0, 50] degrees Celsius
        self.temperature = ctrl.Antecedent(np.arange(0, 51, 1), 'temperature')
        
        # Define temperature membership functions with adaptation
        self.temperature['Very Cold'] = fuzz.trimf(
            self.temperature.universe, 
            [0, temp_centers['Very Cold'], temp_centers['Cold']]
        )
        self.temperature['Cold'] = fuzz.trimf(
            self.temperature.universe,
            [temp_centers['Very Cold'], temp_centers['Cold'], temp_centers['Normal']]
        )
        self.temperature['Normal'] = fuzz.trimf(
            self.temperature.universe,
            [temp_centers['Cold'], temp_centers['Normal'], temp_centers['Warm']]
        )
        self.temperature['Warm'] = fuzz.trimf(
            self.temperature.universe,
            [temp_centers['Normal'], temp_centers['Warm'], temp_centers['Hot']]
        )
        self.temperature['Hot'] = fuzz.trimf(
            self.temperature.universe,
            [temp_centers['Warm'], temp_centers['Hot'], 50]
        )
        
        # Humidity input [0, 100] percent
        self.humidity = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')
        
        # Define humidity membership functions with adaptation
        self.humidity['Very Dry'] = fuzz.trimf(
            self.humidity.universe,
            [0, humidity_centers['Very Dry'], humidity_centers['Dry']]
        )
        self.humidity['Dry'] = fuzz.trimf(
            self.humidity.universe,
            [humidity_centers['Very Dry'], humidity_centers['Dry'], humidity_centers['Normal']]
        )
        self.humidity['Normal'] = fuzz.trimf(
            self.humidity.universe,
            [humidity_centers['Dry'], humidity_centers['Normal'], humidity_centers['Humid']]
        )
        self.humidity['Humid'] = fuzz.trimf(
            self.humidity.universe,
            [humidity_centers['Normal'], humidity_centers['Humid'], humidity_centers['Very Humid']]
        )
        self.humidity['Very Humid'] = fuzz.trimf(
            self.humidity.universe,
            [humidity_centers['Humid'], humidity_centers['Very Humid'], 100]
        )
        
        # ============ OUTPUT VARIABLES ============
        
        # Fan power output [0, 100] percent
        self.fan_power = ctrl.Consequent(np.arange(0, 101, 1), 'fan_power')
        self.fan_power['Off'] = fuzz.trimf(self.fan_power.universe, [0, 0, 20])
        self.fan_power['Very Low'] = fuzz.trimf(self.fan_power.universe, [0, 20, 40])
        self.fan_power['Low'] = fuzz.trimf(self.fan_power.universe, [20, 40, 60])
        self.fan_power['Medium'] = fuzz.trimf(self.fan_power.universe, [40, 60, 80])
        self.fan_power['High'] = fuzz.trimf(self.fan_power.universe, [60, 80, 100])
        self.fan_power['Very High'] = fuzz.trimf(self.fan_power.universe, [80, 100, 100])
        
        # Set defuzzification method to centroid
        self.fan_power.defuzzify_method = 'centroid'
        
        # Misting intensity output [0, 100] percent
        self.misting_intensity = ctrl.Consequent(np.arange(0, 101, 1), 'misting_intensity')
        self.misting_intensity['Off'] = fuzz.trimf(self.misting_intensity.universe, [0, 0, 20])
        self.misting_intensity['Very Low'] = fuzz.trimf(self.misting_intensity.universe, [0, 20, 40])
        self.misting_intensity['Low'] = fuzz.trimf(self.misting_intensity.universe, [20, 40, 60])
        self.misting_intensity['Medium'] = fuzz.trimf(self.misting_intensity.universe, [40, 60, 80])
        self.misting_intensity['High'] = fuzz.trimf(self.misting_intensity.universe, [60, 80, 100])
        self.misting_intensity['Very High'] = fuzz.trimf(self.misting_intensity.universe, [80, 100, 100])
        
        # Set defuzzification method to centroid
        self.misting_intensity.defuzzify_method = 'centroid'
    
    def _setup_rules(self):
        """
        Define the fuzzy rules for the controller.
        
        At least 25 linguistic rules combining temperature and humidity
        to determine fan power and misting intensity.
        """
        self.rules = []
        
        # ============ TEMPERATURE-BASED FAN RULES ============
        
        # Rule 1: If temperature is Very Cold, fan is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'],
            self.fan_power['Off']
        ))
        
        # Rule 2: If temperature is Cold, fan is Very Low
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'],
            self.fan_power['Very Low']
        ))
        
        # Rule 3: If temperature is Normal, fan is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'],
            self.fan_power['Low']
        ))
        
        # Rule 4: If temperature is Warm, fan is High
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'],
            self.fan_power['High']
        ))
        
        # Rule 5: If temperature is Hot, fan is Very High
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'],
            self.fan_power['Very High']
        ))
        
        # ============ HUMIDITY-BASED MISTING RULES ============
        
        # Rule 6: If humidity is Very Dry, misting is Very High
        self.rules.append(ctrl.Rule(
            self.humidity['Very Dry'],
            self.misting_intensity['Very High']
        ))
        
        # Rule 7: If humidity is Dry, misting is High
        self.rules.append(ctrl.Rule(
            self.humidity['Dry'],
            self.misting_intensity['High']
        ))
        
        # Rule 8: If humidity is Normal, misting is Low
        self.rules.append(ctrl.Rule(
            self.humidity['Normal'],
            self.misting_intensity['Low']
        ))
        
        # Rule 9: If humidity is Humid, misting is Very Low
        self.rules.append(ctrl.Rule(
            self.humidity['Humid'],
            self.misting_intensity['Very Low']
        ))
        
        # Rule 10: If humidity is Very Humid, misting is Off
        self.rules.append(ctrl.Rule(
            self.humidity['Very Humid'],
            self.misting_intensity['Off']
        ))
        
        # ============ COMBINED TEMPERATURE-HUMIDITY RULES ============
        
        # Rule 11: If temp is Hot AND humidity is Very Dry, fan is Very High AND misting is High
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'] & self.humidity['Very Dry'],
            (self.fan_power['Very High'], self.misting_intensity['High'])
        ))
        
        # Rule 12: If temp is Hot AND humidity is Dry, fan is Very High AND misting is Medium
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'] & self.humidity['Dry'],
            (self.fan_power['Very High'], self.misting_intensity['Medium'])
        ))
        
        # Rule 13: If temp is Hot AND humidity is Normal, fan is High AND misting is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'] & self.humidity['Normal'],
            (self.fan_power['High'], self.misting_intensity['Low'])
        ))
        
        # Rule 14: If temp is Hot AND humidity is Humid, fan is High AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'] & self.humidity['Humid'],
            (self.fan_power['High'], self.misting_intensity['Off'])
        ))
        
        # Rule 15: If temp is Hot AND humidity is Very Humid, fan is Very High AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Hot'] & self.humidity['Very Humid'],
            (self.fan_power['Very High'], self.misting_intensity['Off'])
        ))
        
        # Rule 16: If temp is Warm AND humidity is Very Dry, fan is Medium AND misting is Very High
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'] & self.humidity['Very Dry'],
            (self.fan_power['Medium'], self.misting_intensity['Very High'])
        ))
        
        # Rule 17: If temp is Warm AND humidity is Dry, fan is Medium AND misting is High
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'] & self.humidity['Dry'],
            (self.fan_power['Medium'], self.misting_intensity['High'])
        ))
        
        # Rule 18: If temp is Warm AND humidity is Normal, fan is Medium AND misting is Medium
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'] & self.humidity['Normal'],
            (self.fan_power['Medium'], self.misting_intensity['Medium'])
        ))
        
        # Rule 19: If temp is Warm AND humidity is Humid, fan is Medium AND misting is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'] & self.humidity['Humid'],
            (self.fan_power['Medium'], self.misting_intensity['Low'])
        ))
        
        # Rule 20: If temp is Warm AND humidity is Very Humid, fan is High AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Warm'] & self.humidity['Very Humid'],
            (self.fan_power['High'], self.misting_intensity['Off'])
        ))
        
        # Rule 21: If temp is Normal AND humidity is Very Dry, fan is Low AND misting is Very High
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'] & self.humidity['Very Dry'],
            (self.fan_power['Low'], self.misting_intensity['Very High'])
        ))
        
        # Rule 22: If temp is Normal AND humidity is Dry, fan is Low AND misting is High
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'] & self.humidity['Dry'],
            (self.fan_power['Low'], self.misting_intensity['High'])
        ))
        
        # Rule 23: If temp is Normal AND humidity is Normal, fan is Low AND misting is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'] & self.humidity['Normal'],
            (self.fan_power['Low'], self.misting_intensity['Low'])
        ))
        
        # Rule 24: If temp is Normal AND humidity is Humid, fan is Very Low AND misting is Very Low
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'] & self.humidity['Humid'],
            (self.fan_power['Very Low'], self.misting_intensity['Very Low'])
        ))
        
        # Rule 25: If temp is Normal AND humidity is Very Humid, fan is Medium AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Normal'] & self.humidity['Very Humid'],
            (self.fan_power['Medium'], self.misting_intensity['Off'])
        ))
        
        # Rule 26: If temp is Cold AND humidity is Very Dry, fan is Off AND misting is Very High
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'] & self.humidity['Very Dry'],
            (self.fan_power['Off'], self.misting_intensity['Very High'])
        ))
        
        # Rule 27: If temp is Cold AND humidity is Dry, fan is Off AND misting is High
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'] & self.humidity['Dry'],
            (self.fan_power['Off'], self.misting_intensity['High'])
        ))
        
        # Rule 28: If temp is Cold AND humidity is Normal, fan is Off AND misting is Medium
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'] & self.humidity['Normal'],
            (self.fan_power['Off'], self.misting_intensity['Medium'])
        ))
        
        # Rule 29: If temp is Cold AND humidity is Humid, fan is Off AND misting is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'] & self.humidity['Humid'],
            (self.fan_power['Off'], self.misting_intensity['Low'])
        ))
        
        # Rule 30: If temp is Cold AND humidity is Very Humid, fan is Very Low AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Cold'] & self.humidity['Very Humid'],
            (self.fan_power['Very Low'], self.misting_intensity['Off'])
        ))
        
        # Rule 31: If temp is Very Cold AND humidity is Very Dry, fan is Off AND misting is High
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'] & self.humidity['Very Dry'],
            (self.fan_power['Off'], self.misting_intensity['High'])
        ))
        
        # Rule 32: If temp is Very Cold AND humidity is Dry, fan is Off AND misting is Medium
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'] & self.humidity['Dry'],
            (self.fan_power['Off'], self.misting_intensity['Medium'])
        ))
        
        # Rule 33: If temp is Very Cold AND humidity is Normal, fan is Off AND misting is Low
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'] & self.humidity['Normal'],
            (self.fan_power['Off'], self.misting_intensity['Low'])
        ))
        
        # Rule 34: If temp is Very Cold AND humidity is Humid, fan is Off AND misting is Very Low
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'] & self.humidity['Humid'],
            (self.fan_power['Off'], self.misting_intensity['Very Low'])
        ))
        
        # Rule 35: If temp is Very Cold AND humidity is Very Humid, fan is Off AND misting is Off
        self.rules.append(ctrl.Rule(
            self.temperature['Very Cold'] & self.humidity['Very Humid'],
            (self.fan_power['Off'], self.misting_intensity['Off'])
        ))
        
        print(f"Mamdani Controller: {len(self.rules)} rules defined")
    
    def _build_control_system(self):
        """Build the fuzzy control system from rules."""
        self.control_system = ctrl.ControlSystem(self.rules)
        self.simulation = ctrl.ControlSystemSimulation(self.control_system)
    
    def compute(self, temperature, humidity, apply_bias=True):
        """
        Compute the control outputs for given temperature and humidity.
        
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
        
        # Set inputs
        self.simulation.input['temperature'] = temperature
        self.simulation.input['humidity'] = humidity
        
        # Compute outputs
        try:
            self.simulation.compute()
            fan = self.simulation.output['fan_power']
            mist = self.simulation.output['misting_intensity']
        except Exception as e:
            print(f"Warning: Computation error - {e}")
            # Default safe values
            fan = 50
            mist = 50
        
        # Apply growth stage bias if enabled
        if apply_bias:
            bias = self.adaptive_params.get_control_bias()
            fan = np.clip(fan + bias['fan_bias'], 0, 100)
            mist = np.clip(mist + bias['mist_bias'], 0, 100)
        
        return fan, mist
    
    def update_adaptive_params(self, plant_species=None, growth_stage=None):
        """
        Update adaptive parameters and rebuild the controller.
        
        Args:
            plant_species (str): New plant species (optional)
            growth_stage (str): New growth stage (optional)
        """
        if plant_species:
            self.adaptive_params.set_plant_species(plant_species)
        if growth_stage:
            self.adaptive_params.set_growth_stage(growth_stage)
        
        # Rebuild the controller with new parameters
        self._setup_fuzzy_variables()
        self._setup_rules()
        self._build_control_system()
    
    def get_membership_values(self, temperature, humidity):
        """
        Get membership degrees for given inputs.
        
        Args:
            temperature (float): Temperature value
            humidity (float): Humidity value
        
        Returns:
            dict: Membership degrees for each fuzzy set
        """
        temp_memberships = {}
        humidity_memberships = {}
        
        for term_name in ['Very Cold', 'Cold', 'Normal', 'Warm', 'Hot']:
            temp_memberships[term_name] = fuzz.interp_membership(
                self.temperature.universe,
                self.temperature[term_name].mf,
                temperature
            )
        
        for term_name in ['Very Dry', 'Dry', 'Normal', 'Humid', 'Very Humid']:
            humidity_memberships[term_name] = fuzz.interp_membership(
                self.humidity.universe,
                self.humidity[term_name].mf,
                humidity
            )
        
        return {'temperature': temp_memberships, 'humidity': humidity_memberships}


# Example usage and testing
if __name__ == "__main__":
    # Create controller with default parameters
    controller = MamdaniController()
    
    # Test with various inputs
    test_cases = [
        (25, 50, "Normal conditions"),
        (40, 30, "Hot and dry"),
        (10, 80, "Cold and humid"),
        (35, 20, "Warm and very dry"),
        (5, 90, "Very cold and very humid")
    ]
    
    print("\n=== Mamdani Controller Test Results ===\n")
    for temp, hum, description in test_cases:
        fan, mist = controller.compute(temp, hum)
        print(f"{description}:")
        print(f"  Input: Temp={temp}°C, Humidity={hum}%")
        print(f"  Output: Fan Power={fan:.1f}%, Misting={mist:.1f}%\n")
    
    # Test with different growth stages
    print("\n=== Testing Adaptive Parameters ===\n")
    for stage in ['Seedling', 'Vegetative', 'Flowering']:
        controller.update_adaptive_params(growth_stage=stage)
        fan, mist = controller.compute(25, 50)
        print(f"{stage} Stage @ 25°C, 50% humidity:")
        print(f"  Fan Power={fan:.1f}%, Misting={mist:.1f}%")
