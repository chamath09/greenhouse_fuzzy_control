# Adaptive Fuzzy Climate Control System for Smart Greenhouse

An intelligent climate control system using fuzzy logic to maintain optimal growing conditions in a greenhouse environment. The system implements both **Mamdani** and **Takagi-Sugeno** fuzzy inference systems with adaptive membership function parameters based on plant species and growth stage.

## 📋 Features

- **Dual Controller Architecture**: Both Mamdani (centroid defuzzification) and Takagi-Sugeno (constant output) controllers
- **Adaptive Membership Functions**: Automatically adjusts fuzzy set parameters based on:
  - Plant species (tomato, lettuce, pepper, cucumber, strawberry)
  - Growth stage (Seedling, Vegetative, Flowering)
- **35+ Fuzzy Rules**: Comprehensive rule base for accurate climate control
- **Simulation Engine**: Generate 20 different environmental scenarios
- **Rich Visualizations**: Membership functions, control surfaces, time-series plots
- **Optional GUI**: Interactive graphical interface for real-time control

## 🌡️ System Inputs/Outputs

### Inputs
| Variable | Range | Fuzzy Sets |
|----------|-------|------------|
| Temperature | 0-50°C | Very Cold, Cold, Normal, Warm, Hot |
| Humidity | 0-100% | Very Dry, Dry, Normal, Humid, Very Humid |
| Growth Stage | Categorical | Seedling, Vegetative, Flowering |

### Outputs
| Variable | Range | Description |
|----------|-------|-------------|
| Fan Power | 0-100% | Ventilation/cooling intensity |
| Misting Intensity | 0-100% | Humidification/cooling spray |

## 📁 Project Structure

```
greenhouse_fuzzy_control/
│
├── main.py                 # Main entry point with CLI menu
├── mamdani_controller.py   # Mamdani fuzzy controller (35 rules)
├── sugeno_controller.py    # Takagi-Sugeno controller (35 rules)
├── adaptive_logic.py       # Adaptive parameter management
├── simulation.py           # Simulation engine (20 scenarios)
├── plots.py                # Visualization functions
├── gui.py                  # Optional GUI application
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🚀 Installation

1. Clone or download this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Command Line Interface

```bash
# Run interactive menu
python main.py

# Run quick demo
python main.py --demo

# Run full simulation (20 scenarios)
python main.py --full

# Launch GUI
python main.py --gui

# Compare controllers
python main.py --compare
```

### Programmatic Usage

```python
from mamdani_controller import MamdaniController
from sugeno_controller import SugenoController
from adaptive_logic import AdaptiveParameters

# Create adaptive parameters for tomato in vegetative stage
params = AdaptiveParameters('tomato', 'Vegetative')

# Initialize controllers
mamdani = MamdaniController(params)
sugeno = SugenoController(params)

# Compute control outputs
temperature = 28.0  # °C
humidity = 55.0     # %

fan_power, misting = mamdani.compute(temperature, humidity)
print(f"Fan: {fan_power:.1f}%, Misting: {misting:.1f}%")
```

### Running Simulations

```python
from simulation import GreenhouseSimulator, generate_20_scenarios

# Create simulator
sim = GreenhouseSimulator('mamdani', 'tomato', 'Flowering')

# Run single scenario
results = sim.run_simulation(hours=24, temp_profile='daily')

# Generate 20 diverse scenarios
all_scenarios = generate_20_scenarios(sim, hours=24)
```

## 🎛️ Adaptive Control Strategy

The system adapts membership function centers based on:

### Plant Species Optimization
| Species | Optimal Temp | Optimal Humidity |
|---------|-------------|------------------|
| Tomato | 24°C | 65% |
| Lettuce | 18°C | 70% |
| Pepper | 26°C | 60% |
| Cucumber | 25°C | 75% |
| Strawberry | 20°C | 70% |

### Growth Stage Adjustments
| Stage | Temp Offset | Humidity Offset | Sensitivity |
|-------|------------|-----------------|-------------|
| Seedling | -2°C | +10% | 1.2 |
| Vegetative | 0°C | 0% | 1.0 |
| Flowering | +2°C | -5% | 1.1 |

## 📊 Sample Rules (Mamdani Controller)

```
Rule 1:  IF temperature IS Hot AND humidity IS Very_Dry 
         THEN fan IS Very_High AND misting IS High

Rule 13: IF temperature IS Normal AND humidity IS Normal 
         THEN fan IS Low AND misting IS Low

Rule 25: IF temperature IS Very_Cold AND humidity IS Very_Humid 
         THEN fan IS Off AND misting IS Off
```

## 📈 Visualization Examples

The system provides multiple visualization options:

1. **Membership Functions**: View fuzzy set distributions for inputs/outputs
2. **Control Surfaces**: 3D visualization of controller behavior
3. **Time Series**: Temperature, humidity, and control actions over time
4. **Scenario Comparison**: Compare multiple simulation scenarios
5. **Controller Comparison**: Mamdani vs Sugeno output differences

## 🧪 Simulation Scenarios

The system generates 20 diverse scenarios including:

- Daily temperature cycles with varying amplitudes
- Random temperature walks
- Heatwave conditions
- Morning fog humidity patterns
- Dry spell conditions
- Extreme hot/cold combinations
- Realistic crop-specific scenarios

## 🔧 Technical Details

### Mamdani Controller
- **Defuzzification**: Centroid method
- **T-norm**: Minimum (AND operation)
- **S-norm**: Maximum (OR operation)
- **Rules**: 35 linguistic rules

### Sugeno Controller
- **Output Type**: Zero-order (constant)
- **Defuzzification**: Weighted average
- **T-norm**: Product (for smooth response)
- **Rules**: 35 rules with normalized outputs [0,1]

## 📝 Requirements

- Python 3.8+
- NumPy >= 1.20.0
- scikit-fuzzy >= 0.4.2
- Matplotlib >= 3.5.0
- tkinter (for GUI, usually included with Python)

## 📄 License

This project is for educational purposes.

## 👩‍💻 Author

Developed for Fuzzy Logic Systems coursework.
