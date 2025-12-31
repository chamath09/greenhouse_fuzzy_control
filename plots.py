"""
Plotting Module for Greenhouse Fuzzy Control System

This module provides visualization functions for displaying simulation results,
membership functions, control surfaces, and system performance metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches


def plot_membership_functions(controller, save_path=None):
    """
    Plot membership functions for temperature and humidity inputs.
    
    Args:
        controller: Fuzzy controller (Mamdani or Sugeno) with membership function data
        save_path (str): Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Fuzzy Membership Functions', fontsize=14, fontweight='bold')
    
    # Temperature membership functions
    ax1 = axes[0, 0]
    temp_universe = np.linspace(0, 50, 500)
    colors = ['#2196F3', '#03A9F4', '#4CAF50', '#FF9800', '#F44336']
    labels = ['Very Cold', 'Cold', 'Normal', 'Warm', 'Hot']
    
    # Get membership function parameters from controller
    if hasattr(controller, 'temp_mf_params'):  # Sugeno
        for label, color in zip(labels, colors):
            center, sigma = controller.temp_mf_params[label]
            mf_values = np.exp(-0.5 * ((temp_universe - center) / sigma) ** 2)
            ax1.plot(temp_universe, mf_values, color=color, linewidth=2, label=label)
            ax1.fill_between(temp_universe, mf_values, alpha=0.2, color=color)
    else:  # Mamdani
        for label, color in zip(labels, colors):
            mf_values = controller.temperature[label].mf
            ax1.plot(controller.temperature.universe, mf_values, color=color, 
                     linewidth=2, label=label)
            ax1.fill_between(controller.temperature.universe, mf_values, 
                             alpha=0.2, color=color)
    
    ax1.set_xlabel('Temperature (°C)', fontsize=11)
    ax1.set_ylabel('Membership Degree', fontsize=11)
    ax1.set_title('Temperature Membership Functions', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 1.05)
    
    # Humidity membership functions
    ax2 = axes[0, 1]
    humidity_universe = np.linspace(0, 100, 500)
    humidity_labels = ['Very Dry', 'Dry', 'Normal', 'Humid', 'Very Humid']
    humidity_colors = ['#FF5722', '#FF9800', '#4CAF50', '#00BCD4', '#2196F3']
    
    if hasattr(controller, 'humidity_mf_params'):  # Sugeno
        for label, color in zip(humidity_labels, humidity_colors):
            center, sigma = controller.humidity_mf_params[label]
            mf_values = np.exp(-0.5 * ((humidity_universe - center) / sigma) ** 2)
            ax2.plot(humidity_universe, mf_values, color=color, linewidth=2, label=label)
            ax2.fill_between(humidity_universe, mf_values, alpha=0.2, color=color)
    else:  # Mamdani
        for label, color in zip(humidity_labels, humidity_colors):
            mf_values = controller.humidity[label].mf
            ax2.plot(controller.humidity.universe, mf_values, color=color,
                     linewidth=2, label=label)
            ax2.fill_between(controller.humidity.universe, mf_values,
                             alpha=0.2, color=color)
    
    ax2.set_xlabel('Humidity (%)', fontsize=11)
    ax2.set_ylabel('Membership Degree', fontsize=11)
    ax2.set_title('Humidity Membership Functions', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 1.05)
    
    # Fan power output membership functions (for Mamdani)
    ax3 = axes[1, 0]
    output_labels = ['Off', 'Very Low', 'Low', 'Medium', 'High', 'Very High']
    output_colors = ['#9E9E9E', '#607D8B', '#795548', '#FF9800', '#F44336', '#B71C1C']
    
    if hasattr(controller, 'fan_power'):  # Mamdani
        for label, color in zip(output_labels, output_colors):
            mf_values = controller.fan_power[label].mf
            ax3.plot(controller.fan_power.universe, mf_values, color=color,
                     linewidth=2, label=label)
            ax3.fill_between(controller.fan_power.universe, mf_values,
                             alpha=0.2, color=color)
        ax3.set_title('Fan Power Output Membership Functions (Mamdani)', fontsize=12)
    else:
        # For Sugeno, show constant outputs distribution
        fan_outputs = [rule[2] for rule in controller.rules]
        ax3.hist(fan_outputs, bins=20, color='#2196F3', alpha=0.7, edgecolor='black')
        ax3.set_title('Fan Power Output Distribution (Sugeno)', fontsize=12)
    
    ax3.set_xlabel('Fan Power (%)', fontsize=11)
    ax3.set_ylabel('Membership Degree / Count', fontsize=11)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 100)
    
    # Misting intensity output membership functions
    ax4 = axes[1, 1]
    mist_colors = ['#9E9E9E', '#B3E5FC', '#81D4FA', '#4FC3F7', '#29B6F6', '#0288D1']
    
    if hasattr(controller, 'misting_intensity'):  # Mamdani
        for label, color in zip(output_labels, mist_colors):
            mf_values = controller.misting_intensity[label].mf
            ax4.plot(controller.misting_intensity.universe, mf_values, color=color,
                     linewidth=2, label=label)
            ax4.fill_between(controller.misting_intensity.universe, mf_values,
                             alpha=0.2, color=color)
        ax4.set_title('Misting Intensity Output Membership Functions (Mamdani)', fontsize=12)
    else:
        # For Sugeno, show constant outputs distribution
        mist_outputs = [rule[3] for rule in controller.rules]
        ax4.hist(mist_outputs, bins=20, color='#4CAF50', alpha=0.7, edgecolor='black')
        ax4.set_title('Misting Intensity Output Distribution (Sugeno)', fontsize=12)
    
    ax4.set_xlabel('Misting Intensity (%)', fontsize=11)
    ax4.set_ylabel('Membership Degree / Count', fontsize=11)
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 100)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Membership functions plot saved to {save_path}")
    
    plt.show()


def plot_control_surface(controller, output='fan', resolution=50, save_path=None):
    """
    Plot 3D control surface for the fuzzy controller.
    
    Args:
        controller: Fuzzy controller (Mamdani or Sugeno)
        output (str): 'fan' or 'misting' to select which output to plot
        resolution (int): Grid resolution for the surface
        save_path (str): Optional path to save the figure
    """
    # Create temperature and humidity grids
    temp_range = np.linspace(0, 50, resolution)
    humidity_range = np.linspace(0, 100, resolution)
    T, H = np.meshgrid(temp_range, humidity_range)
    
    # Compute outputs for each point
    Z = np.zeros_like(T)
    for i in range(resolution):
        for j in range(resolution):
            fan, mist = controller.compute(T[i, j], H[i, j], apply_bias=False)
            Z[i, j] = fan if output == 'fan' else mist
    
    # Create 3D plot
    fig = plt.figure(figsize=(14, 6))
    
    # 3D surface plot
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(T, H, Z, cmap='viridis', alpha=0.8,
                            linewidth=0, antialiased=True)
    
    ax1.set_xlabel('Temperature (°C)', fontsize=10)
    ax1.set_ylabel('Humidity (%)', fontsize=10)
    output_label = 'Fan Power' if output == 'fan' else 'Misting Intensity'
    ax1.set_zlabel(f'{output_label} (%)', fontsize=10)
    ax1.set_title(f'3D Control Surface: {output_label}', fontsize=12, fontweight='bold')
    fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=10)
    
    # 2D contour plot
    ax2 = fig.add_subplot(122)
    contour = ax2.contourf(T, H, Z, levels=20, cmap='viridis')
    ax2.contour(T, H, Z, levels=10, colors='white', alpha=0.5, linewidths=0.5)
    
    ax2.set_xlabel('Temperature (°C)', fontsize=11)
    ax2.set_ylabel('Humidity (%)', fontsize=11)
    ax2.set_title(f'Contour Plot: {output_label}', fontsize=12, fontweight='bold')
    fig.colorbar(contour, ax=ax2, label=f'{output_label} (%)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Control surface plot saved to {save_path}")
    
    plt.show()


def plot_simulation_results(results, save_path=None):
    """
    Plot simulation results over time.
    
    Args:
        results (dict): Simulation results containing time series data
        save_path (str): Optional path to save the figure
    """
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    time = results['time']
    
    # Temperature vs Time
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time, results['temperature'], 'r-', linewidth=2, label='Temperature')
    ax1.axhline(y=results.get('optimal_temp', 24), color='g', linestyle='--', 
                alpha=0.7, label=f"Optimal ({results.get('optimal_temp', 24)}°C)")
    ax1.fill_between(time, results.get('optimal_temp', 24) - 5,
                     results.get('optimal_temp', 24) + 5,
                     alpha=0.2, color='green', label='Comfort Zone')
    ax1.set_xlabel('Time (hours)', fontsize=11)
    ax1.set_ylabel('Temperature (°C)', fontsize=11)
    ax1.set_title('Temperature vs Time', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Humidity vs Time
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(time, results['humidity'], 'b-', linewidth=2, label='Humidity')
    ax2.axhline(y=results.get('optimal_humidity', 65), color='g', linestyle='--',
                alpha=0.7, label=f"Optimal ({results.get('optimal_humidity', 65)}%)")
    ax2.fill_between(time, results.get('optimal_humidity', 65) - 15,
                     results.get('optimal_humidity', 65) + 15,
                     alpha=0.2, color='green', label='Comfort Zone')
    ax2.set_xlabel('Time (hours)', fontsize=11)
    ax2.set_ylabel('Humidity (%)', fontsize=11)
    ax2.set_title('Humidity vs Time', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Fan Power vs Time
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(time, results['fan_power'], 'orange', linewidth=2, label='Fan Power')
    ax3.fill_between(time, 0, results['fan_power'], alpha=0.3, color='orange')
    ax3.set_xlabel('Time (hours)', fontsize=11)
    ax3.set_ylabel('Fan Power (%)', fontsize=11)
    ax3.set_title('Fan Power vs Time', fontsize=12, fontweight='bold')
    ax3.set_ylim(0, 105)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    # Misting Intensity vs Time
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(time, results['misting_intensity'], 'cyan', linewidth=2, 
             label='Misting Intensity')
    ax4.fill_between(time, 0, results['misting_intensity'], alpha=0.3, color='cyan')
    ax4.set_xlabel('Time (hours)', fontsize=11)
    ax4.set_ylabel('Misting Intensity (%)', fontsize=11)
    ax4.set_title('Misting Intensity vs Time', fontsize=12, fontweight='bold')
    ax4.set_ylim(0, 105)
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    # Combined inputs and outputs
    ax5 = fig.add_subplot(gs[2, :])
    
    # Normalize for comparison
    temp_norm = (np.array(results['temperature']) - 0) / 50 * 100
    humidity_norm = results['humidity']
    
    ax5.plot(time, temp_norm, 'r-', linewidth=2, alpha=0.7, label='Temperature (normalized)')
    ax5.plot(time, humidity_norm, 'b-', linewidth=2, alpha=0.7, label='Humidity')
    ax5.plot(time, results['fan_power'], 'orange', linewidth=2, 
             linestyle='--', label='Fan Power')
    ax5.plot(time, results['misting_intensity'], 'cyan', linewidth=2,
             linestyle='--', label='Misting Intensity')
    
    ax5.set_xlabel('Time (hours)', fontsize=11)
    ax5.set_ylabel('Normalized Value / Percentage', fontsize=11)
    ax5.set_title('System Overview: Inputs and Control Actions', fontsize=12, fontweight='bold')
    ax5.legend(loc='upper right', ncol=2)
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim(0, 105)
    
    # Add scenario information
    info_text = (f"Plant: {results.get('plant', 'tomato').capitalize()}, "
                 f"Stage: {results.get('growth_stage', 'Vegetative')}, "
                 f"Controller: {results.get('controller_type', 'Unknown')}")
    fig.suptitle(info_text, fontsize=13, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Simulation results plot saved to {save_path}")
    
    plt.show()


def plot_scenario_comparison(scenarios_data, save_path=None):
    """
    Plot comparison of multiple simulation scenarios.
    
    Args:
        scenarios_data (list): List of scenario result dictionaries
        save_path (str): Optional path to save the figure
    """
    n_scenarios = len(scenarios_data)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Scenario Comparison', fontsize=14, fontweight='bold')
    
    # Color map for scenarios
    colors = plt.cm.viridis(np.linspace(0, 1, n_scenarios))
    
    # Temperature comparison
    ax1 = axes[0, 0]
    for i, scenario in enumerate(scenarios_data):
        label = f"Scenario {i+1}"
        ax1.plot(scenario['time'], scenario['temperature'], color=colors[i],
                 linewidth=1.5, alpha=0.7, label=label)
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Temperature (°C)')
    ax1.set_title('Temperature Profiles')
    ax1.grid(True, alpha=0.3)
    if n_scenarios <= 10:
        ax1.legend(loc='upper right', fontsize=8)
    
    # Humidity comparison
    ax2 = axes[0, 1]
    for i, scenario in enumerate(scenarios_data):
        ax2.plot(scenario['time'], scenario['humidity'], color=colors[i],
                 linewidth=1.5, alpha=0.7)
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Humidity (%)')
    ax2.set_title('Humidity Profiles')
    ax2.grid(True, alpha=0.3)
    
    # Fan Power comparison
    ax3 = axes[1, 0]
    for i, scenario in enumerate(scenarios_data):
        ax3.plot(scenario['time'], scenario['fan_power'], color=colors[i],
                 linewidth=1.5, alpha=0.7)
    ax3.set_xlabel('Time (hours)')
    ax3.set_ylabel('Fan Power (%)')
    ax3.set_title('Fan Power Responses')
    ax3.grid(True, alpha=0.3)
    
    # Misting Intensity comparison
    ax4 = axes[1, 1]
    for i, scenario in enumerate(scenarios_data):
        ax4.plot(scenario['time'], scenario['misting_intensity'], color=colors[i],
                 linewidth=1.5, alpha=0.7)
    ax4.set_xlabel('Time (hours)')
    ax4.set_ylabel('Misting Intensity (%)')
    ax4.set_title('Misting Intensity Responses')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Scenario comparison plot saved to {save_path}")
    
    plt.show()


def plot_controller_comparison(mamdani_results, sugeno_results, save_path=None):
    """
    Compare Mamdani and Sugeno controller outputs.
    
    Args:
        mamdani_results (dict): Results from Mamdani controller
        sugeno_results (dict): Results from Sugeno controller
        save_path (str): Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mamdani vs Sugeno Controller Comparison', fontsize=14, fontweight='bold')
    
    time = mamdani_results['time']
    
    # Temperature (same for both)
    ax1 = axes[0, 0]
    ax1.plot(time, mamdani_results['temperature'], 'r-', linewidth=2, label='Temperature')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Temperature (°C)')
    ax1.set_title('Input: Temperature Profile')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Humidity (same for both)
    ax2 = axes[0, 1]
    ax2.plot(time, mamdani_results['humidity'], 'b-', linewidth=2, label='Humidity')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Humidity (%)')
    ax2.set_title('Input: Humidity Profile')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Fan Power comparison
    ax3 = axes[1, 0]
    ax3.plot(time, mamdani_results['fan_power'], 'orange', linewidth=2,
             label='Mamdani', linestyle='-')
    ax3.plot(time, sugeno_results['fan_power'], 'red', linewidth=2,
             label='Sugeno', linestyle='--')
    ax3.fill_between(time, mamdani_results['fan_power'], sugeno_results['fan_power'],
                     alpha=0.3, color='gray', label='Difference')
    ax3.set_xlabel('Time (hours)')
    ax3.set_ylabel('Fan Power (%)')
    ax3.set_title('Fan Power: Mamdani vs Sugeno')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Misting Intensity comparison
    ax4 = axes[1, 1]
    ax4.plot(time, mamdani_results['misting_intensity'], 'cyan', linewidth=2,
             label='Mamdani', linestyle='-')
    ax4.plot(time, sugeno_results['misting_intensity'], 'blue', linewidth=2,
             label='Sugeno', linestyle='--')
    ax4.fill_between(time, mamdani_results['misting_intensity'],
                     sugeno_results['misting_intensity'],
                     alpha=0.3, color='gray', label='Difference')
    ax4.set_xlabel('Time (hours)')
    ax4.set_ylabel('Misting Intensity (%)')
    ax4.set_title('Misting Intensity: Mamdani vs Sugeno')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Controller comparison plot saved to {save_path}")
    
    plt.show()


def plot_adaptation_effect(results_by_stage, save_path=None):
    """
    Plot the effect of adaptation across different growth stages.
    
    Args:
        results_by_stage (dict): Dictionary with growth stage as key and results as value
        save_path (str): Optional path to save the figure
    """
    stages = list(results_by_stage.keys())
    n_stages = len(stages)
    
    fig, axes = plt.subplots(1, n_stages, figsize=(5*n_stages, 4))
    if n_stages == 1:
        axes = [axes]
    
    colors = {'Seedling': '#4CAF50', 'Vegetative': '#2196F3', 'Flowering': '#E91E63'}
    
    for ax, stage in zip(axes, stages):
        results = results_by_stage[stage]
        color = colors.get(stage, '#9E9E9E')
        
        ax.plot(results['time'], results['fan_power'], color=color,
                linewidth=2, label='Fan Power')
        ax.plot(results['time'], results['misting_intensity'], color=color,
                linewidth=2, linestyle='--', label='Misting')
        
        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('Output (%)')
        ax.set_title(f'{stage} Stage', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
    
    fig.suptitle('Adaptive Control Across Growth Stages', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Adaptation effect plot saved to {save_path}")
    
    plt.show()


def plot_statistics_summary(all_scenarios_stats, save_path=None):
    """
    Plot summary statistics for all scenarios.
    
    Args:
        all_scenarios_stats (list): List of statistics dictionaries for each scenario
        save_path (str): Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Simulation Statistics Summary', fontsize=14, fontweight='bold')
    
    n_scenarios = len(all_scenarios_stats)
    x = np.arange(n_scenarios)
    
    # Extract statistics
    avg_temps = [s['avg_temperature'] for s in all_scenarios_stats]
    avg_fans = [s['avg_fan_power'] for s in all_scenarios_stats]
    avg_mists = [s['avg_misting'] for s in all_scenarios_stats]
    energy = [s.get('energy_consumption', s['avg_fan_power'] + s['avg_misting']) 
              for s in all_scenarios_stats]
    
    # Average Temperature
    ax1 = axes[0, 0]
    bars1 = ax1.bar(x, avg_temps, color='red', alpha=0.7, edgecolor='black')
    ax1.axhline(y=np.mean(avg_temps), color='darkred', linestyle='--', 
                label=f'Mean: {np.mean(avg_temps):.1f}°C')
    ax1.set_xlabel('Scenario')
    ax1.set_ylabel('Average Temperature (°C)')
    ax1.set_title('Average Temperature per Scenario')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Average Fan Power
    ax2 = axes[0, 1]
    bars2 = ax2.bar(x, avg_fans, color='orange', alpha=0.7, edgecolor='black')
    ax2.axhline(y=np.mean(avg_fans), color='darkorange', linestyle='--',
                label=f'Mean: {np.mean(avg_fans):.1f}%')
    ax2.set_xlabel('Scenario')
    ax2.set_ylabel('Average Fan Power (%)')
    ax2.set_title('Average Fan Power per Scenario')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Average Misting
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x, avg_mists, color='cyan', alpha=0.7, edgecolor='black')
    ax3.axhline(y=np.mean(avg_mists), color='darkcyan', linestyle='--',
                label=f'Mean: {np.mean(avg_mists):.1f}%')
    ax3.set_xlabel('Scenario')
    ax3.set_ylabel('Average Misting Intensity (%)')
    ax3.set_title('Average Misting Intensity per Scenario')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Energy Consumption (fan + misting)
    ax4 = axes[1, 1]
    bars4 = ax4.bar(x, energy, color='purple', alpha=0.7, edgecolor='black')
    ax4.axhline(y=np.mean(energy), color='purple', linestyle='--',
                label=f'Mean: {np.mean(energy):.1f}')
    ax4.set_xlabel('Scenario')
    ax4.set_ylabel('Energy Index (arbitrary units)')
    ax4.set_title('Combined Energy Consumption Index')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Statistics summary plot saved to {save_path}")
    
    plt.show()


# Example usage
if __name__ == "__main__":
    print("Plotting module loaded. Use functions to visualize fuzzy control system data.")
    print("Available functions:")
    print("  - plot_membership_functions(controller)")
    print("  - plot_control_surface(controller, output='fan')")
    print("  - plot_simulation_results(results)")
    print("  - plot_scenario_comparison(scenarios_data)")
    print("  - plot_controller_comparison(mamdani_results, sugeno_results)")
    print("  - plot_adaptation_effect(results_by_stage)")
    print("  - plot_statistics_summary(all_scenarios_stats)")
