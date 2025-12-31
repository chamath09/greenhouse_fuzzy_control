"""
Simulation Module for Greenhouse Fuzzy Control System

This module provides simulation capabilities for testing the fuzzy controllers
under various environmental conditions. Generates 20 scenarios with varying
temperature and humidity profiles.
"""

import numpy as np
from mamdani_controller import MamdaniController
from sugeno_controller import SugenoController
from adaptive_logic import AdaptiveParameters
from plots import (plot_simulation_results, plot_scenario_comparison,
                   plot_controller_comparison, plot_membership_functions,
                   plot_control_surface, plot_adaptation_effect,
                   plot_statistics_summary)


class GreenhouseSimulator:
    """
    Simulator for greenhouse climate control using fuzzy logic controllers.
    
    This class generates realistic environmental scenarios and evaluates
    the performance of Mamdani and Sugeno controllers.
    """
    
    def __init__(self, controller_type='mamdani', plant_species='tomato',
                 growth_stage='Vegetative'):
        """
        Initialize the simulator with a specific controller.
        
        Args:
            controller_type (str): 'mamdani' or 'sugeno'
            plant_species (str): Type of plant being grown
            growth_stage (str): Current growth stage
        """
        self.controller_type = controller_type
        self.adaptive_params = AdaptiveParameters(plant_species, growth_stage)
        
        if controller_type.lower() == 'mamdani':
            self.controller = MamdaniController(self.adaptive_params)
        else:
            self.controller = SugenoController(self.adaptive_params)
        
        self.plant_species = plant_species
        self.growth_stage = growth_stage
    
    def generate_temperature_profile(self, hours, profile_type='daily',
                                      base_temp=25, amplitude=10, noise=2):
        """
        Generate a temperature profile over time.
        
        Args:
            hours (int): Duration in hours
            profile_type (str): 'daily', 'random', 'step', 'constant'
            base_temp (float): Base temperature in Celsius
            amplitude (float): Temperature variation amplitude
            noise (float): Random noise magnitude
        
        Returns:
            tuple: (time array, temperature array)
        """
        time = np.linspace(0, hours, hours * 10)  # 10 samples per hour
        
        if profile_type == 'daily':
            # Sinusoidal pattern simulating day/night cycle
            # Peak at noon (12h), minimum at midnight
            temperature = base_temp + amplitude * np.sin(2 * np.pi * (time - 6) / 24)
            
        elif profile_type == 'random':
            # Random walk with drift
            temperature = np.zeros(len(time))
            temperature[0] = base_temp
            for i in range(1, len(time)):
                temperature[i] = temperature[i-1] + np.random.normal(0, 0.3)
            temperature = np.clip(temperature, 0, 50)
            
        elif profile_type == 'step':
            # Step changes at regular intervals
            temperature = np.ones(len(time)) * base_temp
            n_steps = 5
            step_size = len(time) // n_steps
            for i in range(n_steps):
                temp_change = np.random.uniform(-amplitude, amplitude)
                temperature[i*step_size:(i+1)*step_size] += temp_change
            
        elif profile_type == 'heatwave':
            # Simulating a heatwave event
            temperature = base_temp + amplitude * np.sin(2 * np.pi * (time - 6) / 24)
            # Add heatwave in the middle
            mid_start = len(time) // 3
            mid_end = 2 * len(time) // 3
            temperature[mid_start:mid_end] += 10
            
        else:  # constant
            temperature = np.ones(len(time)) * base_temp
        
        # Add noise
        temperature += np.random.normal(0, noise, len(time))
        temperature = np.clip(temperature, 0, 50)
        
        return time, temperature
    
    def generate_humidity_profile(self, hours, profile_type='inverse_temp',
                                   base_humidity=60, amplitude=20, noise=5,
                                   temperature=None):
        """
        Generate a humidity profile over time.
        
        Args:
            hours (int): Duration in hours
            profile_type (str): 'inverse_temp', 'random', 'constant', 'morning_fog'
            base_humidity (float): Base humidity percentage
            amplitude (float): Humidity variation amplitude
            noise (float): Random noise magnitude
            temperature (np.array): Temperature array for correlation
        
        Returns:
            np.array: Humidity array
        """
        n_samples = hours * 10
        time = np.linspace(0, hours, n_samples)
        
        if profile_type == 'inverse_temp' and temperature is not None:
            # Humidity inversely correlated with temperature
            temp_normalized = (temperature - np.min(temperature)) / (np.max(temperature) - np.min(temperature) + 0.01)
            humidity = base_humidity + amplitude * (1 - temp_normalized)
            
        elif profile_type == 'random':
            # Random walk
            humidity = np.zeros(n_samples)
            humidity[0] = base_humidity
            for i in range(1, n_samples):
                humidity[i] = humidity[i-1] + np.random.normal(0, 1)
            
        elif profile_type == 'morning_fog':
            # High humidity in early morning, dropping during day
            humidity = base_humidity - amplitude * np.sin(2 * np.pi * time / 24)
            humidity[:n_samples//6] += 15  # Extra humidity in early morning
            
        elif profile_type == 'dry_spell':
            # Gradually decreasing humidity
            humidity = base_humidity - amplitude * time / hours
            
        else:  # constant
            humidity = np.ones(n_samples) * base_humidity
        
        # Add noise
        humidity += np.random.normal(0, noise, n_samples)
        humidity = np.clip(humidity, 0, 100)
        
        return humidity
    
    def run_simulation(self, hours=24, temp_profile='daily', humidity_profile='inverse_temp',
                       base_temp=25, base_humidity=60, temp_amplitude=10, 
                       humidity_amplitude=20, apply_bias=True):
        """
        Run a single simulation scenario.
        
        Args:
            hours (int): Simulation duration in hours
            temp_profile (str): Temperature profile type
            humidity_profile (str): Humidity profile type
            base_temp (float): Base temperature
            base_humidity (float): Base humidity
            temp_amplitude (float): Temperature variation amplitude
            humidity_amplitude (float): Humidity variation amplitude
            apply_bias (bool): Whether to apply growth stage bias
        
        Returns:
            dict: Simulation results with time series data
        """
        # Generate input profiles
        time, temperature = self.generate_temperature_profile(
            hours, temp_profile, base_temp, temp_amplitude
        )
        humidity = self.generate_humidity_profile(
            hours, humidity_profile, base_humidity, humidity_amplitude,
            temperature=temperature
        )
        
        # Initialize output arrays
        n_samples = len(time)
        fan_power = np.zeros(n_samples)
        misting_intensity = np.zeros(n_samples)
        
        # Run controller for each time step
        for i in range(n_samples):
            fan, mist = self.controller.compute(temperature[i], humidity[i], apply_bias)
            fan_power[i] = fan
            misting_intensity[i] = mist
        
        # Calculate statistics
        results = {
            'time': time,
            'temperature': temperature,
            'humidity': humidity,
            'fan_power': fan_power,
            'misting_intensity': misting_intensity,
            'controller_type': self.controller_type.capitalize(),
            'plant': self.plant_species,
            'growth_stage': self.growth_stage,
            'optimal_temp': self.adaptive_params.optimal_temp,
            'optimal_humidity': self.adaptive_params.optimal_humidity,
            'statistics': self._calculate_statistics(temperature, humidity, 
                                                      fan_power, misting_intensity)
        }
        
        return results
    
    def _calculate_statistics(self, temperature, humidity, fan_power, misting_intensity):
        """
        Calculate performance statistics for a simulation.
        
        Returns:
            dict: Statistics including averages, min, max, and energy metrics
        """
        optimal_temp = self.adaptive_params.optimal_temp
        optimal_humidity = self.adaptive_params.optimal_humidity
        
        # Temperature deviation from optimal
        temp_deviation = np.abs(temperature - optimal_temp)
        
        # Humidity deviation from optimal
        humidity_deviation = np.abs(humidity - optimal_humidity)
        
        # Energy consumption index (simplified)
        energy_index = np.mean(fan_power) + np.mean(misting_intensity)
        
        # Comfort time (percentage of time within optimal range)
        temp_in_range = np.sum((temperature >= optimal_temp - 5) & 
                               (temperature <= optimal_temp + 5)) / len(temperature) * 100
        humidity_in_range = np.sum((humidity >= optimal_humidity - 15) &
                                   (humidity <= optimal_humidity + 15)) / len(humidity) * 100
        
        return {
            'avg_temperature': np.mean(temperature),
            'min_temperature': np.min(temperature),
            'max_temperature': np.max(temperature),
            'avg_temp_deviation': np.mean(temp_deviation),
            'avg_humidity': np.mean(humidity),
            'min_humidity': np.min(humidity),
            'max_humidity': np.max(humidity),
            'avg_humidity_deviation': np.mean(humidity_deviation),
            'avg_fan_power': np.mean(fan_power),
            'max_fan_power': np.max(fan_power),
            'avg_misting': np.mean(misting_intensity),
            'max_misting': np.max(misting_intensity),
            'energy_consumption': energy_index,
            'temp_comfort_percentage': temp_in_range,
            'humidity_comfort_percentage': humidity_in_range
        }
    
    def update_growth_stage(self, stage):
        """Update the growth stage and rebuild controller."""
        self.growth_stage = stage
        self.adaptive_params.set_growth_stage(stage)
        if hasattr(self.controller, 'update_adaptive_params'):
            self.controller.update_adaptive_params(growth_stage=stage)
    
    def update_plant_species(self, species):
        """Update the plant species and rebuild controller."""
        self.plant_species = species
        self.adaptive_params.set_plant_species(species)
        if hasattr(self.controller, 'update_adaptive_params'):
            self.controller.update_adaptive_params(plant_species=species)


def generate_20_scenarios(simulator, hours=24):
    """
    Generate 20 different simulation scenarios with varying conditions.
    
    Args:
        simulator: GreenhouseSimulator instance
        hours (int): Duration of each simulation in hours
    
    Returns:
        list: List of 20 scenario result dictionaries
    """
    scenarios = []
    
    # Scenario configurations
    scenario_configs = [
        # 1-4: Different temperature profiles at normal humidity
        {'temp_profile': 'daily', 'base_temp': 25, 'temp_amp': 10, 
         'humidity_profile': 'constant', 'base_humidity': 60},
        {'temp_profile': 'daily', 'base_temp': 30, 'temp_amp': 12,
         'humidity_profile': 'constant', 'base_humidity': 60},
        {'temp_profile': 'random', 'base_temp': 22, 'temp_amp': 8,
         'humidity_profile': 'constant', 'base_humidity': 60},
        {'temp_profile': 'step', 'base_temp': 25, 'temp_amp': 15,
         'humidity_profile': 'constant', 'base_humidity': 60},
        
        # 5-8: Different humidity profiles at normal temperature
        {'temp_profile': 'constant', 'base_temp': 25, 'temp_amp': 0,
         'humidity_profile': 'inverse_temp', 'base_humidity': 50},
        {'temp_profile': 'constant', 'base_temp': 25, 'temp_amp': 0,
         'humidity_profile': 'morning_fog', 'base_humidity': 70},
        {'temp_profile': 'constant', 'base_temp': 25, 'temp_amp': 0,
         'humidity_profile': 'random', 'base_humidity': 55},
        {'temp_profile': 'constant', 'base_temp': 25, 'temp_amp': 0,
         'humidity_profile': 'dry_spell', 'base_humidity': 80},
        
        # 9-12: Combined variations
        {'temp_profile': 'daily', 'base_temp': 28, 'temp_amp': 8,
         'humidity_profile': 'inverse_temp', 'base_humidity': 65},
        {'temp_profile': 'daily', 'base_temp': 22, 'temp_amp': 6,
         'humidity_profile': 'morning_fog', 'base_humidity': 75},
        {'temp_profile': 'heatwave', 'base_temp': 30, 'temp_amp': 10,
         'humidity_profile': 'inverse_temp', 'base_humidity': 40},
        {'temp_profile': 'random', 'base_temp': 26, 'temp_amp': 12,
         'humidity_profile': 'random', 'base_humidity': 60},
        
        # 13-16: Extreme conditions
        {'temp_profile': 'daily', 'base_temp': 35, 'temp_amp': 10,
         'humidity_profile': 'constant', 'base_humidity': 30},  # Hot & dry
        {'temp_profile': 'daily', 'base_temp': 15, 'temp_amp': 5,
         'humidity_profile': 'constant', 'base_humidity': 85},  # Cold & humid
        {'temp_profile': 'daily', 'base_temp': 38, 'temp_amp': 8,
         'humidity_profile': 'inverse_temp', 'base_humidity': 85},  # Hot & humid
        {'temp_profile': 'step', 'base_temp': 12, 'temp_amp': 20,
         'humidity_profile': 'dry_spell', 'base_humidity': 40},  # Cold & dry
        
        # 17-20: Realistic greenhouse scenarios
        {'temp_profile': 'daily', 'base_temp': 24, 'temp_amp': 8,
         'humidity_profile': 'inverse_temp', 'base_humidity': 70},  # Optimal tomato
        {'temp_profile': 'daily', 'base_temp': 18, 'temp_amp': 5,
         'humidity_profile': 'morning_fog', 'base_humidity': 75},  # Optimal lettuce
        {'temp_profile': 'heatwave', 'base_temp': 26, 'temp_amp': 6,
         'humidity_profile': 'inverse_temp', 'base_humidity': 60},  # Summer stress
        {'temp_profile': 'daily', 'base_temp': 20, 'temp_amp': 10,
         'humidity_profile': 'inverse_temp', 'base_humidity': 65},  # Spring conditions
    ]
    
    print(f"\nGenerating {len(scenario_configs)} scenarios...")
    
    for i, config in enumerate(scenario_configs):
        print(f"  Running scenario {i+1}/{len(scenario_configs)}...", end='\r')
        
        result = simulator.run_simulation(
            hours=hours,
            temp_profile=config['temp_profile'],
            humidity_profile=config['humidity_profile'],
            base_temp=config['base_temp'],
            base_humidity=config['base_humidity'],
            temp_amplitude=config['temp_amp'],
            humidity_amplitude=20
        )
        result['scenario_id'] = i + 1
        result['config'] = config
        scenarios.append(result)
    
    print(f"\nGenerated {len(scenarios)} scenarios successfully!")
    return scenarios


def run_full_simulation():
    """
    Run the complete simulation with both controllers and generate all plots.
    """
    print("=" * 60)
    print("   Greenhouse Fuzzy Control System - Full Simulation")
    print("=" * 60)
    
    # ============ Part 1: Mamdani Controller Simulation ============
    print("\n[1/6] Initializing Mamdani Controller...")
    mamdani_sim = GreenhouseSimulator('mamdani', 'tomato', 'Vegetative')
    
    print("[2/6] Running 20 scenarios with Mamdani controller...")
    mamdani_scenarios = generate_20_scenarios(mamdani_sim, hours=24)
    
    # ============ Part 2: Sugeno Controller Simulation ============
    print("\n[3/6] Initializing Sugeno Controller...")
    sugeno_sim = GreenhouseSimulator('sugeno', 'tomato', 'Vegetative')
    
    print("[4/6] Running 20 scenarios with Sugeno controller...")
    sugeno_scenarios = generate_20_scenarios(sugeno_sim, hours=24)
    
    # ============ Part 3: Generate Plots ============
    print("\n[5/6] Generating visualization plots...")
    
    # Plot 1: Membership functions for both controllers
    print("  - Plotting Mamdani membership functions...")
    plot_membership_functions(mamdani_sim.controller)
    
    print("  - Plotting Sugeno membership functions...")
    plot_membership_functions(sugeno_sim.controller)
    
    # Plot 2: Control surfaces
    print("  - Plotting Mamdani control surfaces...")
    plot_control_surface(mamdani_sim.controller, output='fan')
    plot_control_surface(mamdani_sim.controller, output='misting')
    
    print("  - Plotting Sugeno control surfaces...")
    plot_control_surface(sugeno_sim.controller, output='fan')
    
    # Plot 3: Sample simulation results
    print("  - Plotting sample simulation results...")
    plot_simulation_results(mamdani_scenarios[0])  # First scenario
    plot_simulation_results(mamdani_scenarios[10])  # Heatwave scenario
    
    # Plot 4: Scenario comparison
    print("  - Plotting scenario comparisons...")
    plot_scenario_comparison(mamdani_scenarios[:10])  # First 10 scenarios
    
    # Plot 5: Controller comparison
    print("  - Plotting Mamdani vs Sugeno comparison...")
    # Use same scenario for fair comparison
    mamdani_single = mamdani_sim.run_simulation(hours=24, temp_profile='daily')
    sugeno_single = sugeno_sim.run_simulation(hours=24, temp_profile='daily')
    plot_controller_comparison(mamdani_single, sugeno_single)
    
    # Plot 6: Adaptation effects across growth stages
    print("  - Plotting adaptation effects...")
    results_by_stage = {}
    for stage in ['Seedling', 'Vegetative', 'Flowering']:
        mamdani_sim.update_growth_stage(stage)
        results_by_stage[stage] = mamdani_sim.run_simulation(hours=24, temp_profile='daily')
    plot_adaptation_effect(results_by_stage)
    
    # Plot 7: Statistics summary
    print("  - Plotting statistics summary...")
    mamdani_stats = [s['statistics'] for s in mamdani_scenarios]
    plot_statistics_summary(mamdani_stats)
    
    # ============ Part 4: Print Summary ============
    print("\n[6/6] Simulation Complete!")
    print("\n" + "=" * 60)
    print("   SIMULATION SUMMARY")
    print("=" * 60)
    
    print(f"\n{'Controller':<15} {'Avg Fan':<12} {'Avg Mist':<12} {'Comfort%':<12}")
    print("-" * 50)
    
    mamdani_avg_fan = np.mean([s['statistics']['avg_fan_power'] for s in mamdani_scenarios])
    mamdani_avg_mist = np.mean([s['statistics']['avg_misting'] for s in mamdani_scenarios])
    mamdani_comfort = np.mean([s['statistics']['temp_comfort_percentage'] for s in mamdani_scenarios])
    
    sugeno_avg_fan = np.mean([s['statistics']['avg_fan_power'] for s in sugeno_scenarios])
    sugeno_avg_mist = np.mean([s['statistics']['avg_misting'] for s in sugeno_scenarios])
    sugeno_comfort = np.mean([s['statistics']['temp_comfort_percentage'] for s in sugeno_scenarios])
    
    print(f"{'Mamdani':<15} {mamdani_avg_fan:<12.1f} {mamdani_avg_mist:<12.1f} {mamdani_comfort:<12.1f}")
    print(f"{'Sugeno':<15} {sugeno_avg_fan:<12.1f} {sugeno_avg_mist:<12.1f} {sugeno_comfort:<12.1f}")
    
    print("\n" + "=" * 60)
    print("   All plots have been displayed!")
    print("=" * 60)
    
    return mamdani_scenarios, sugeno_scenarios


def run_quick_demo():
    """
    Run a quick demonstration with fewer scenarios and plots.
    """
    print("=" * 60)
    print("   Greenhouse Fuzzy Control - Quick Demo")
    print("=" * 60)
    
    # Initialize controllers
    print("\nInitializing controllers...")
    mamdani_sim = GreenhouseSimulator('mamdani', 'tomato', 'Vegetative')
    sugeno_sim = GreenhouseSimulator('sugeno', 'tomato', 'Vegetative')
    
    # Run single scenario
    print("Running simulation...")
    mamdani_result = mamdani_sim.run_simulation(hours=24, temp_profile='daily')
    sugeno_result = sugeno_sim.run_simulation(hours=24, temp_profile='daily')
    
    # Display results
    print("\n--- Mamdani Controller Results ---")
    stats = mamdani_result['statistics']
    print(f"Average Temperature: {stats['avg_temperature']:.1f}°C")
    print(f"Average Fan Power: {stats['avg_fan_power']:.1f}%")
    print(f"Average Misting: {stats['avg_misting']:.1f}%")
    print(f"Temperature Comfort: {stats['temp_comfort_percentage']:.1f}%")
    
    print("\n--- Sugeno Controller Results ---")
    stats = sugeno_result['statistics']
    print(f"Average Temperature: {stats['avg_temperature']:.1f}°C")
    print(f"Average Fan Power: {stats['avg_fan_power']:.1f}%")
    print(f"Average Misting: {stats['avg_misting']:.1f}%")
    print(f"Temperature Comfort: {stats['temp_comfort_percentage']:.1f}%")
    
    # Generate plots
    print("\nGenerating plots...")
    plot_simulation_results(mamdani_result)
    plot_controller_comparison(mamdani_result, sugeno_result)
    
    print("\nDemo complete!")
    return mamdani_result, sugeno_result


# Main execution
if __name__ == "__main__":
    import sys
    
    print("\nGreenhouse Fuzzy Control System Simulator")
    print("-" * 40)
    print("Options:")
    print("  1. Run full simulation (20 scenarios, all plots)")
    print("  2. Run quick demo (1 scenario, basic plots)")
    print("  3. Exit")
    
    try:
        choice = input("\nEnter choice (1/2/3): ").strip()
    except EOFError:
        choice = '2'  # Default to quick demo for non-interactive
    
    if choice == '1':
        run_full_simulation()
    elif choice == '2':
        run_quick_demo()
    else:
        print("Exiting...")
