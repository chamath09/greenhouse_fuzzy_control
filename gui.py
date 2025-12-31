"""
GUI Module for Greenhouse Fuzzy Control System (Optional)

This module provides a graphical user interface for interactive control
and visualization of the greenhouse climate control system.
Requires: tkinter (usually included with Python)
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading

# Import controllers
try:
    from mamdani_controller import MamdaniController
    from sugeno_controller import SugenoController
    from adaptive_logic import AdaptiveParameters
    from simulation import GreenhouseSimulator
except ImportError as e:
    print(f"Warning: Could not import modules: {e}")
    print("Make sure all controller files are in the same directory.")


class GreenhouseControlGUI:
    """
    Graphical User Interface for the Greenhouse Fuzzy Control System.
    
    Provides interactive controls for:
    - Setting temperature and humidity values
    - Selecting plant species and growth stage
    - Switching between Mamdani and Sugeno controllers
    - Real-time visualization of control outputs
    """
    
    def __init__(self, root):
        """
        Initialize the GUI.
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Greenhouse Fuzzy Control System")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        
        # Initialize controllers
        self.adaptive_params = AdaptiveParameters('tomato', 'Vegetative')
        self.mamdani_controller = MamdaniController(self.adaptive_params)
        self.sugeno_controller = SugenoController(self.adaptive_params)
        self.current_controller = self.mamdani_controller
        self.controller_type = tk.StringVar(value='Mamdani')
        
        # Variables
        self.temperature = tk.DoubleVar(value=25.0)
        self.humidity = tk.DoubleVar(value=50.0)
        self.plant_species = tk.StringVar(value='tomato')
        self.growth_stage = tk.StringVar(value='Vegetative')
        
        # Output variables
        self.fan_power = tk.DoubleVar(value=0.0)
        self.misting = tk.DoubleVar(value=0.0)
        
        # Build UI
        self._create_widgets()
        self._update_outputs()
    
    def _create_widgets(self):
        """Create all GUI widgets."""
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding="10")
        control_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        # Right panel - Visualization
        viz_frame = ttk.LabelFrame(main_frame, text="Visualization", padding="10")
        viz_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=2)
        main_frame.rowconfigure(0, weight=1)
        
        # ============ Control Panel Widgets ============
        
        # Controller Selection
        controller_frame = ttk.LabelFrame(control_frame, text="Controller Type", padding="5")
        controller_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=5)
        
        ttk.Radiobutton(controller_frame, text="Mamdani", variable=self.controller_type,
                        value="Mamdani", command=self._switch_controller).grid(row=0, column=0, padx=10)
        ttk.Radiobutton(controller_frame, text="Sugeno", variable=self.controller_type,
                        value="Sugeno", command=self._switch_controller).grid(row=0, column=1, padx=10)
        
        # Plant Settings
        plant_frame = ttk.LabelFrame(control_frame, text="Plant Settings", padding="5")
        plant_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=5)
        
        ttk.Label(plant_frame, text="Species:").grid(row=0, column=0, sticky="w", padx=5)
        species_combo = ttk.Combobox(plant_frame, textvariable=self.plant_species,
                                      values=['tomato', 'lettuce', 'pepper', 'cucumber', 'strawberry'],
                                      state='readonly', width=15)
        species_combo.grid(row=0, column=1, padx=5, pady=2)
        species_combo.bind('<<ComboboxSelected>>', self._update_plant_settings)
        
        ttk.Label(plant_frame, text="Growth Stage:").grid(row=1, column=0, sticky="w", padx=5)
        stage_combo = ttk.Combobox(plant_frame, textvariable=self.growth_stage,
                                    values=['Seedling', 'Vegetative', 'Flowering'],
                                    state='readonly', width=15)
        stage_combo.grid(row=1, column=1, padx=5, pady=2)
        stage_combo.bind('<<ComboboxSelected>>', self._update_plant_settings)
        
        # Temperature Input
        temp_frame = ttk.LabelFrame(control_frame, text="Temperature (°C)", padding="5")
        temp_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.temp_scale = ttk.Scale(temp_frame, from_=0, to=50, variable=self.temperature,
                                     orient='horizontal', length=200, command=self._on_input_change)
        self.temp_scale.grid(row=0, column=0, padx=5, pady=5)
        
        self.temp_label = ttk.Label(temp_frame, text="25.0 °C", font=('Arial', 12, 'bold'))
        self.temp_label.grid(row=0, column=1, padx=10)
        
        # Temperature quick buttons
        temp_btn_frame = ttk.Frame(temp_frame)
        temp_btn_frame.grid(row=1, column=0, columnspan=2)
        for temp in [10, 20, 25, 30, 40]:
            ttk.Button(temp_btn_frame, text=f"{temp}°C", width=5,
                       command=lambda t=temp: self._set_temp(t)).pack(side='left', padx=2)
        
        # Humidity Input
        hum_frame = ttk.LabelFrame(control_frame, text="Humidity (%)", padding="5")
        hum_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.hum_scale = ttk.Scale(hum_frame, from_=0, to=100, variable=self.humidity,
                                    orient='horizontal', length=200, command=self._on_input_change)
        self.hum_scale.grid(row=0, column=0, padx=5, pady=5)
        
        self.hum_label = ttk.Label(hum_frame, text="50.0 %", font=('Arial', 12, 'bold'))
        self.hum_label.grid(row=0, column=1, padx=10)
        
        # Humidity quick buttons
        hum_btn_frame = ttk.Frame(hum_frame)
        hum_btn_frame.grid(row=1, column=0, columnspan=2)
        for hum in [20, 40, 60, 80, 95]:
            ttk.Button(hum_btn_frame, text=f"{hum}%", width=5,
                       command=lambda h=hum: self._set_humidity(h)).pack(side='left', padx=2)
        
        # Output Display
        output_frame = ttk.LabelFrame(control_frame, text="Control Outputs", padding="10")
        output_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=10)
        
        # Fan Power
        ttk.Label(output_frame, text="Fan Power:", font=('Arial', 10)).grid(row=0, column=0, sticky="w")
        self.fan_progress = ttk.Progressbar(output_frame, length=150, mode='determinate')
        self.fan_progress.grid(row=0, column=1, padx=5, pady=2)
        self.fan_value_label = ttk.Label(output_frame, text="0.0%", font=('Arial', 10, 'bold'))
        self.fan_value_label.grid(row=0, column=2, padx=5)
        
        # Misting Intensity
        ttk.Label(output_frame, text="Misting:", font=('Arial', 10)).grid(row=1, column=0, sticky="w")
        self.mist_progress = ttk.Progressbar(output_frame, length=150, mode='determinate')
        self.mist_progress.grid(row=1, column=1, padx=5, pady=2)
        self.mist_value_label = ttk.Label(output_frame, text="0.0%", font=('Arial', 10, 'bold'))
        self.mist_value_label.grid(row=1, column=2, padx=5)
        
        # Optimal Conditions Display
        optimal_frame = ttk.LabelFrame(control_frame, text="Optimal Conditions", padding="5")
        optimal_frame.grid(row=5, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.optimal_temp_label = ttk.Label(optimal_frame, text="Optimal Temp: 24.0 °C")
        self.optimal_temp_label.grid(row=0, column=0, sticky="w", padx=5)
        
        self.optimal_hum_label = ttk.Label(optimal_frame, text="Optimal Humidity: 65.0 %")
        self.optimal_hum_label.grid(row=1, column=0, sticky="w", padx=5)
        
        # Action Buttons
        btn_frame = ttk.Frame(control_frame)
        btn_frame.grid(row=6, column=0, columnspan=2, pady=10)
        
        ttk.Button(btn_frame, text="Run Simulation", command=self._run_simulation).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="Run All Simulations", command=self._run_all_scenarios).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="Show Surfaces", command=self._show_surfaces).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="Reset", command=self._reset).pack(side='left', padx=5)
            def _run_all_scenarios(self):
                """Run all 20 simulation scenarios in a background thread and show results."""
                def worker():
                    import time
                    from simulation import GreenhouseSimulator, generate_20_scenarios
                    from plots import plot_scenario_comparison
                    controller_type = 'mamdani' if self.controller_type.get() == 'Mamdani' else 'sugeno'
                    sim = GreenhouseSimulator(controller_type, self.plant_species.get(), self.growth_stage.get())
                    scenarios = generate_20_scenarios(sim, hours=24)
                    # Show summary and plot in a new window
                    self.root.after(0, lambda: self._show_all_scenarios_results(scenarios))
                threading.Thread(target=worker, daemon=True).start()

            def _show_all_scenarios_results(self, scenarios):
                """Display summary and plot for all scenarios in a new window."""
                import matplotlib.pyplot as plt
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                from plots import plot_scenario_comparison
                # Create new window
                result_window = tk.Toplevel(self.root)
                result_window.title("All Simulations Results")
                result_window.geometry("900x700")
                # Summary text
                stats = [s['statistics'] for s in scenarios]
                avg_temp = np.mean([s['avg_temperature'] for s in stats])
                avg_fan = np.mean([s['avg_fan_power'] for s in stats])
                avg_mist = np.mean([s['avg_misting'] for s in stats])
                comfort = np.mean([s['temp_comfort_percentage'] for s in stats])
                summary = (f"Average Temperature: {avg_temp:.1f}°C\n"
                           f"Average Fan Power: {avg_fan:.1f}%\n"
                           f"Average Misting: {avg_mist:.1f}%\n"
                           f"Temperature Comfort: {comfort:.1f}%\n"
                           f"Scenarios: {len(scenarios)}")
                label = tk.Label(result_window, text=summary, font=("Arial", 12), justify="left")
                label.pack(pady=10)
                # Plot scenario comparison using matplotlib
                fig = plt.Figure(figsize=(10, 6), dpi=100)
                # Use the plot_scenario_comparison logic but on our own Figure
                import matplotlib
                matplotlib.use('Agg')
                from plots import plot_scenario_comparison as plot_comp
                # Use a workaround to plot on our Figure
                axarr = fig.subplots(2, 2)
                # Prepare data for plotting
                time = scenarios[0]['time']
                for i, scenario in enumerate(scenarios[:4]):
                    ax = axarr.flat[i]
                    ax.plot(time, scenario['temperature'], label='Temp', color='red')
                    ax.plot(time, scenario['humidity'], label='Humidity', color='blue')
                    ax.plot(time, scenario['fan_power'], label='Fan', color='orange', linestyle='--')
                    ax.plot(time, scenario['misting_intensity'], label='Mist', color='cyan', linestyle='--')
                    ax.set_title(f"Scenario {i+1}")
                    ax.legend(fontsize=8)
                    ax.grid(True, alpha=0.3)
                fig.tight_layout()
                canvas = FigureCanvasTkAgg(fig, master=result_window)
                canvas.get_tk_widget().pack(fill='both', expand=True)
                canvas.draw()
        
        # ============ Visualization Panel ============
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=viz_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Initial plot
        self._update_plot()
    
    def _switch_controller(self):
        """Switch between Mamdani and Sugeno controllers."""
        if self.controller_type.get() == 'Mamdani':
            self.current_controller = self.mamdani_controller
        else:
            self.current_controller = self.sugeno_controller
        self._update_outputs()
    
    def _update_plant_settings(self, event=None):
        """Update plant and growth stage settings."""
        species = self.plant_species.get()
        stage = self.growth_stage.get()
        
        self.adaptive_params.set_plant_species(species)
        self.adaptive_params.set_growth_stage(stage)
        
        # Rebuild controllers with new parameters
        self.mamdani_controller = MamdaniController(self.adaptive_params)
        self.sugeno_controller = SugenoController(self.adaptive_params)
        
        if self.controller_type.get() == 'Mamdani':
            self.current_controller = self.mamdani_controller
        else:
            self.current_controller = self.sugeno_controller
        
        # Update optimal display
        self.optimal_temp_label.config(
            text=f"Optimal Temp: {self.adaptive_params.optimal_temp:.1f} °C")
        self.optimal_hum_label.config(
            text=f"Optimal Humidity: {self.adaptive_params.optimal_humidity:.1f} %")
        
        self._update_outputs()
    
    def _on_input_change(self, event=None):
        """Handle input slider changes."""
        self.temp_label.config(text=f"{self.temperature.get():.1f} °C")
        self.hum_label.config(text=f"{self.humidity.get():.1f} %")
        self._update_outputs()
    
    def _set_temp(self, value):
        """Set temperature to specific value."""
        self.temperature.set(value)
        self._on_input_change()
    
    def _set_humidity(self, value):
        """Set humidity to specific value."""
        self.humidity.set(value)
        self._on_input_change()
    
    def _update_outputs(self):
        """Compute and update output displays."""
        temp = self.temperature.get()
        hum = self.humidity.get()
        
        fan, mist = self.current_controller.compute(temp, hum)
        
        self.fan_power.set(fan)
        self.misting.set(mist)
        
        # Update progress bars
        self.fan_progress['value'] = fan
        self.mist_progress['value'] = mist
        
        # Update labels
        self.fan_value_label.config(text=f"{fan:.1f}%")
        self.mist_value_label.config(text=f"{mist:.1f}%")
        
        # Update plot
        self._update_plot()
    
    def _update_plot(self):
        """Update the visualization plot."""
        self.fig.clear()
        
        # Create 2x2 subplot layout
        ax1 = self.fig.add_subplot(221)
        ax2 = self.fig.add_subplot(222)
        ax3 = self.fig.add_subplot(223)
        ax4 = self.fig.add_subplot(224)
        
        temp = self.temperature.get()
        hum = self.humidity.get()
        fan = self.fan_power.get()
        mist = self.misting.get()
        
        # Plot 1: Current state visualization
        ax1.bar(['Temperature\n(normalized)', 'Humidity'], 
                [temp/50*100, hum], color=['red', 'blue'], alpha=0.7)
        ax1.axhline(y=self.adaptive_params.optimal_temp/50*100, color='red', 
                    linestyle='--', alpha=0.5, label='Opt Temp')
        ax1.axhline(y=self.adaptive_params.optimal_humidity, color='blue',
                    linestyle='--', alpha=0.5, label='Opt Hum')
        ax1.set_ylim(0, 100)
        ax1.set_ylabel('Value (%)')
        ax1.set_title('Current Inputs')
        ax1.legend(loc='upper right', fontsize=8)
        
        # Plot 2: Output visualization
        ax2.bar(['Fan Power', 'Misting'], [fan, mist], 
                color=['orange', 'cyan'], alpha=0.7)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel('Output (%)')
        ax2.set_title('Control Outputs')
        
        # Plot 3: Temperature membership
        temp_universe = np.linspace(0, 50, 200)
        labels = ['Very Cold', 'Cold', 'Normal', 'Warm', 'Hot']
        colors = ['#2196F3', '#03A9F4', '#4CAF50', '#FF9800', '#F44336']
        
        if hasattr(self.current_controller, 'temp_mf_params'):  # Sugeno
            for label, color in zip(labels, colors):
                center, sigma = self.current_controller.temp_mf_params[label]
                mf = np.exp(-0.5 * ((temp_universe - center) / sigma) ** 2)
                ax3.plot(temp_universe, mf, color=color, label=label, linewidth=1.5)
        else:  # Mamdani
            for label, color in zip(labels, colors):
                ax3.plot(self.current_controller.temperature.universe,
                        self.current_controller.temperature[label].mf,
                        color=color, label=label, linewidth=1.5)
        
        ax3.axvline(x=temp, color='black', linestyle='--', linewidth=2, label='Current')
        ax3.set_xlabel('Temperature (°C)')
        ax3.set_ylabel('Membership')
        ax3.set_title('Temperature MF')
        ax3.legend(loc='upper right', fontsize=6)
        ax3.set_xlim(0, 50)
        
        # Plot 4: Humidity membership
        hum_universe = np.linspace(0, 100, 200)
        hum_labels = ['Very Dry', 'Dry', 'Normal', 'Humid', 'Very Humid']
        hum_colors = ['#FF5722', '#FF9800', '#4CAF50', '#00BCD4', '#2196F3']
        
        if hasattr(self.current_controller, 'humidity_mf_params'):  # Sugeno
            for label, color in zip(hum_labels, hum_colors):
                center, sigma = self.current_controller.humidity_mf_params[label]
                mf = np.exp(-0.5 * ((hum_universe - center) / sigma) ** 2)
                ax4.plot(hum_universe, mf, color=color, label=label, linewidth=1.5)
        else:  # Mamdani
            for label, color in zip(hum_labels, hum_colors):
                ax4.plot(self.current_controller.humidity.universe,
                        self.current_controller.humidity[label].mf,
                        color=color, label=label, linewidth=1.5)
        
        ax4.axvline(x=hum, color='black', linestyle='--', linewidth=2, label='Current')
        ax4.set_xlabel('Humidity (%)')
        ax4.set_ylabel('Membership')
        ax4.set_title('Humidity MF')
        ax4.legend(loc='upper right', fontsize=6)
        ax4.set_xlim(0, 100)
        
        self.fig.suptitle(f'{self.controller_type.get()} Controller - '
                         f'{self.plant_species.get().capitalize()} ({self.growth_stage.get()})',
                         fontsize=11, fontweight='bold')
        self.fig.tight_layout()
        self.canvas.draw()
    
    def _run_simulation(self):
        """Run a full day simulation."""
        controller_type = 'mamdani' if self.controller_type.get() == 'Mamdani' else 'sugeno'
        
        sim = GreenhouseSimulator(controller_type, 
                                  self.plant_species.get(),
                                  self.growth_stage.get())
        
        results = sim.run_simulation(hours=24, temp_profile='daily')
        
        # Show results in new window
        result_window = tk.Toplevel(self.root)
        result_window.title("Simulation Results")
        result_window.geometry("800x600")
        
        fig = Figure(figsize=(8, 6), dpi=100)
        
        ax1 = fig.add_subplot(211)
        ax1.plot(results['time'], results['temperature'], 'r-', label='Temperature')
        ax1.plot(results['time'], results['humidity'], 'b-', label='Humidity')
        ax1.set_ylabel('Value')
        ax1.set_title('Environmental Conditions')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(212)
        ax2.plot(results['time'], results['fan_power'], 'orange', label='Fan Power')
        ax2.plot(results['time'], results['misting_intensity'], 'cyan', label='Misting')
        ax2.set_xlabel('Time (hours)')
        ax2.set_ylabel('Output (%)')
        ax2.set_title('Control Actions')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=result_window)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        canvas.draw()
    
    def _show_surfaces(self):
        """Show 3D control surfaces."""
        from plots import plot_control_surface
        plot_control_surface(self.current_controller, output='fan')
        plot_control_surface(self.current_controller, output='misting')
    
    def _reset(self):
        """Reset to default values."""
        self.temperature.set(25.0)
        self.humidity.set(50.0)
        self.plant_species.set('tomato')
        self.growth_stage.set('Vegetative')
        self.controller_type.set('Mamdani')
        self._update_plant_settings()
        self._switch_controller()
        self._on_input_change()


def run_gui():
    """Launch the GUI application."""
    root = tk.Tk()
    app = GreenhouseControlGUI(root)
    root.mainloop()


if __name__ == "__main__":
    print("Launching Greenhouse Fuzzy Control GUI...")
    run_gui()
