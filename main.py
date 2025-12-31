"""
Greenhouse Fuzzy Control System - Main Entry Point

This is the main module for the Adaptive Fuzzy Climate Control System
for Smart Greenhouses. It provides entry points for running simulations,
demonstrations, and the GUI.

Usage:
    python main.py              # Run interactive menu
    python main.py --demo       # Run quick demo
    python main.py --full       # Run full simulation (20 scenarios)
    python main.py --gui        # Launch GUI application
"""

import sys
import argparse


def print_banner():
    """Print application banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║     ADAPTIVE FUZZY CLIMATE CONTROL SYSTEM FOR GREENHOUSE      ║
    ╠═══════════════════════════════════════════════════════════════╣
    ║  Controllers: Mamdani (Centroid) & Takagi-Sugeno (Constant)   ║
    ║  Inputs: Temperature [0-50°C], Humidity [0-100%]              ║
    ║  Outputs: Fan Power [0-100%], Misting Intensity [0-100%]      ║
    ║  Adaptive Feature: Growth Stage & Plant Species Adaptation    ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_interactive_menu():
    """Run interactive command-line menu."""
    from simulation import run_full_simulation, run_quick_demo, GreenhouseSimulator
    from plots import (plot_membership_functions, plot_control_surface,
                       plot_simulation_results)
    from mamdani_controller import MamdaniController
    from sugeno_controller import SugenoController
    from adaptive_logic import AdaptiveParameters
    
    while True:
        print("\n" + "=" * 50)
        print("   MAIN MENU")
        print("=" * 50)
        print("  1. Run Quick Demo (single scenario)")
        print("  2. Run Full Simulation (20 scenarios)")
        print("  3. Interactive Controller Test")
        print("  4. View Membership Functions")
        print("  5. View Control Surfaces")
        print("  6. Compare Controllers")
        print("  7. Test Adaptive Parameters")
        print("  8. Launch GUI")
        print("  9. Exit")
        print("-" * 50)
        
        try:
            choice = input("Enter choice (1-9): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break
        
        if choice == '1':
            run_quick_demo()
        
        elif choice == '2':
            run_full_simulation()
        
        elif choice == '3':
            interactive_test()
        
        elif choice == '4':
            print("\nSelect controller type:")
            print("  1. Mamdani")
            print("  2. Sugeno")
            ctrl_choice = input("Choice: ").strip()
            
            if ctrl_choice == '1':
                controller = MamdaniController()
            else:
                controller = SugenoController()
            
            plot_membership_functions(controller)
        
        elif choice == '5':
            print("\nGenerating control surfaces...")
            controller = MamdaniController()
            plot_control_surface(controller, output='fan')
            plot_control_surface(controller, output='misting')
        
        elif choice == '6':
            compare_controllers()
        
        elif choice == '7':
            test_adaptive_parameters()
        
        elif choice == '8':
            try:
                from gui import run_gui
                run_gui()
            except Exception as e:
                print(f"Could not launch GUI: {e}")
                print("Make sure tkinter is installed.")
        
        elif choice == '9':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please try again.")


def interactive_test():
    """Interactive controller testing mode."""
    from mamdani_controller import MamdaniController
    from sugeno_controller import SugenoController
    from adaptive_logic import AdaptiveParameters
    
    print("\n=== Interactive Controller Test ===")
    print("Enter 'q' to quit, 'switch' to change controller")
    print("-" * 40)
    
    # Initialize
    params = AdaptiveParameters('tomato', 'Vegetative')
    mamdani = MamdaniController(params)
    sugeno = SugenoController(params)
    current = mamdani
    controller_name = "Mamdani"
    
    while True:
        try:
            user_input = input(f"\n[{controller_name}] Enter temp,humidity (e.g., 25,50): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        
        if user_input.lower() == 'q':
            break
        
        if user_input.lower() == 'switch':
            if controller_name == "Mamdani":
                current = sugeno
                controller_name = "Sugeno"
            else:
                current = mamdani
                controller_name = "Mamdani"
            print(f"Switched to {controller_name} controller")
            continue
        
        try:
            parts = user_input.split(',')
            temp = float(parts[0].strip())
            hum = float(parts[1].strip())
            
            fan, mist = current.compute(temp, hum)
            
            print(f"\nInput:  Temperature = {temp:.1f}°C, Humidity = {hum:.1f}%")
            print(f"Output: Fan Power = {fan:.1f}%, Misting = {mist:.1f}%")
            
            # Show status indicators
            print("\nStatus:")
            if temp < 15:
                print("  🥶 Temperature: COLD - Minimal ventilation")
            elif temp < 30:
                print("  ✅ Temperature: NORMAL - Standard operation")
            else:
                print("  🔥 Temperature: HOT - Maximum cooling")
            
            if hum < 40:
                print("  🏜️ Humidity: DRY - Increase misting")
            elif hum < 70:
                print("  ✅ Humidity: NORMAL - Standard operation")
            else:
                print("  💧 Humidity: HUMID - Reduce misting, increase ventilation")
                
        except (ValueError, IndexError):
            print("Invalid input format. Use: temperature,humidity (e.g., 25,50)")


def compare_controllers():
    """Compare Mamdani and Sugeno controllers."""
    from mamdani_controller import MamdaniController
    from sugeno_controller import SugenoController
    import numpy as np
    
    print("\n=== Controller Comparison ===")
    
    mamdani = MamdaniController()
    sugeno = SugenoController()
    
    # Test points
    test_points = [
        (10, 30), (10, 50), (10, 80),
        (25, 30), (25, 50), (25, 80),
        (40, 30), (40, 50), (40, 80)
    ]
    
    print(f"\n{'Temp':>6} {'Hum':>6} | {'Mamdani Fan':>12} {'Mamdani Mist':>12} | {'Sugeno Fan':>11} {'Sugeno Mist':>12}")
    print("-" * 80)
    
    differences_fan = []
    differences_mist = []
    
    for temp, hum in test_points:
        m_fan, m_mist = mamdani.compute(temp, hum, apply_bias=False)
        s_fan, s_mist = sugeno.compute(temp, hum, apply_bias=False)
        
        differences_fan.append(abs(m_fan - s_fan))
        differences_mist.append(abs(m_mist - s_mist))
        
        print(f"{temp:>6.1f} {hum:>6.1f} | {m_fan:>12.1f} {m_mist:>12.1f} | {s_fan:>11.1f} {s_mist:>12.1f}")
    
    print("-" * 80)
    print(f"\nAverage Fan Power Difference: {np.mean(differences_fan):.2f}%")
    print(f"Average Misting Difference: {np.mean(differences_mist):.2f}%")
    print(f"Max Fan Power Difference: {np.max(differences_fan):.2f}%")
    print(f"Max Misting Difference: {np.max(differences_mist):.2f}%")


def test_adaptive_parameters():
    """Test adaptive parameter functionality."""
    from adaptive_logic import AdaptiveParameters
    from mamdani_controller import MamdaniController
    
    print("\n=== Adaptive Parameters Test ===")
    
    # Test different plants
    print("\n--- Plant Species Comparison ---")
    print(f"{'Plant':<12} {'Opt Temp':>10} {'Opt Hum':>10} {'Fan@25,50':>12} {'Mist@25,50':>12}")
    print("-" * 60)
    
    for plant in ['tomato', 'lettuce', 'pepper', 'cucumber', 'strawberry']:
        params = AdaptiveParameters(plant, 'Vegetative')
        controller = MamdaniController(params)
        fan, mist = controller.compute(25, 50)
        print(f"{plant:<12} {params.optimal_temp:>10.1f} {params.optimal_humidity:>10.1f} "
              f"{fan:>12.1f} {mist:>12.1f}")
    
    # Test different growth stages
    print("\n--- Growth Stage Comparison (Tomato) ---")
    print(f"{'Stage':<12} {'Opt Temp':>10} {'Opt Hum':>10} {'Sensitivity':>12} {'Fan Bias':>10} {'Mist Bias':>10}")
    print("-" * 70)
    
    for stage in ['Seedling', 'Vegetative', 'Flowering']:
        params = AdaptiveParameters('tomato', stage)
        bias = params.get_control_bias()
        print(f"{stage:<12} {params.optimal_temp:>10.1f} {params.optimal_humidity:>10.1f} "
              f"{params.sensitivity:>12.1f} {bias['fan_bias']:>10.1f} {bias['mist_bias']:>10.1f}")
    
    # Show adaptation effect on control outputs
    print("\n--- Control Output with Adaptation (Tomato @ 28°C, 55%) ---")
    print(f"{'Stage':<12} {'Fan Power':>12} {'Misting':>12}")
    print("-" * 40)
    
    for stage in ['Seedling', 'Vegetative', 'Flowering']:
        params = AdaptiveParameters('tomato', stage)
        controller = MamdaniController(params)
        fan, mist = controller.compute(28, 55)
        print(f"{stage:<12} {fan:>12.1f} {mist:>12.1f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Adaptive Fuzzy Climate Control System for Smart Greenhouses'
    )
    parser.add_argument('--demo', action='store_true', 
                        help='Run quick demo simulation')
    parser.add_argument('--full', action='store_true',
                        help='Run full simulation with 20 scenarios')
    parser.add_argument('--gui', action='store_true',
                        help='Launch graphical user interface')
    parser.add_argument('--compare', action='store_true',
                        help='Compare Mamdani and Sugeno controllers')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.demo:
        from simulation import run_quick_demo
        run_quick_demo()
    elif args.full:
        from simulation import run_full_simulation
        run_full_simulation()
    elif args.gui:
        try:
            from gui import run_gui
            run_gui()
        except Exception as e:
            print(f"Could not launch GUI: {e}")
            print("Falling back to interactive menu...")
            run_interactive_menu()
    elif args.compare:
        compare_controllers()
    else:
        run_interactive_menu()


if __name__ == "__main__":
    main()
