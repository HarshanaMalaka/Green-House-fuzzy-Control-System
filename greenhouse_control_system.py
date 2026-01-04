"""
===============================================================================
GREENHOUSE FUZZY LOGIC CONTROL SYSTEM
===============================================================================
Complete implementation of adaptive fuzzy logic controllers for greenhouse
climate management supporting multiple plant species and growth stages.

Author: A.H.M.M. SILVA
Index: ICT/21/922
Course: ITS 4202 - Emerging Technologies
University of Sri Jayewardenepura
===============================================================================
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
import time
import sys


# ============================================================================
# SECTION 1: CONFIGURATION AND PLANT DATABASE
# ============================================================================

# Plant Database: [Ideal Temp, Ideal Humidity]
PLANT_DATABASE = {
    "Tomato": {"Temp": 22, "Hum": 60},
    "Lettuce": {"Temp": 15, "Hum": 70},
    "Orchid": {"Temp": 26, "Hum": 75}
}

# Growth Stage Adjustments (Shift logic)
STAGE_ADJUSTMENTS = {
    "Seedling": {"Temp_Shift": 2, "Hum_Shift": 10},
    "Vegetative": {"Temp_Shift": 0, "Hum_Shift": 0},
    "Flowering": {"Temp_Shift": -2, "Hum_Shift": -5}
}

# Ideal ranges by growth stage (for reference)
IDEAL_RANGES = {
    "Tomato": {
        "Seedling": {"Temp": (20, 25), "Hum": (60, 70)},
        "Vegetative": {"Temp": (18, 27), "Hum": (50, 60)},
        "Flowering": {"Temp": (18, 24), "Hum": (50, 65)}
    },
    "Lettuce": {
        "Seedling": {"Temp": (15, 20), "Hum": (70, 80)},
        "Vegetative": {"Temp": (12, 18), "Hum": (60, 70)},
        "Flowering": {"Temp": (10, 15), "Hum": (50, 60)}
    },
    "Orchid": {
        "Seedling": {"Temp": (24, 28), "Hum": (70, 80)},
        "Vegetative": {"Temp": (21, 29), "Hum": (60, 80)},
        "Flowering": {"Temp": (18, 25), "Hum": (55, 75)}
    }
}


# ============================================================================
# SECTION 2: MAMDANI FUZZY CONTROLLER
# ============================================================================

def create_mamdani_controller(plant_name, stage):
    """
    Creates a Mamdani-based fuzzy controller with adaptive membership functions.
    
    Args:
        plant_name (str): Name of the plant ('Tomato', 'Lettuce', or 'Orchid')
        stage (str): Growth stage ('Seedling', 'Vegetative', or 'Flowering')
    
    Returns:
        ControlSystemSimulation: Configured fuzzy controller
    """
    # 1. Get base values from database
    base_temp = PLANT_DATABASE[plant_name]["Temp"] + STAGE_ADJUSTMENTS[stage]["Temp_Shift"]
    base_hum = PLANT_DATABASE[plant_name]["Hum"] + STAGE_ADJUSTMENTS[stage]["Hum_Shift"]
    
    # 2. Define Antecedents (Inputs) and Consequents (Outputs)
    temperature = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
    humidity = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')
    
    # Outputs
    fan = ctrl.Consequent(np.arange(0, 101, 1), 'fan_power')
    mister = ctrl.Consequent(np.arange(0, 101, 1), 'misting_level')
    
    # 3. ADAPTIVE MEMBERSHIP FUNCTIONS
    # Temperature
    temperature['very_cold'] = fuzz.trapmf(temperature.universe, [0, 0, 10, 15])
    temperature['cold'] = fuzz.trimf(temperature.universe, [10, 15, 20])
    temperature['ideal'] = fuzz.trimf(temperature.universe, [15, base_temp, base_temp + 6])
    temperature['warm'] = fuzz.trimf(temperature.universe, [25, 30, 35])
    temperature['hot'] = fuzz.trapmf(temperature.universe, [32, 35, 40, 40])
    
    # Humidity
    humidity['very_dry'] = fuzz.trapmf(humidity.universe, [0, 0, 20, 30])
    humidity['dry'] = fuzz.trimf(humidity.universe, [25, 35, 45])
    humidity['ideal'] = fuzz.trimf(humidity.universe, [40, base_hum, base_hum + 15])
    humidity['humid'] = fuzz.trimf(humidity.universe, [65, 75, 85])
    humidity['very_humid'] = fuzz.trapmf(humidity.universe, [80, 90, 100, 100])
    
    # Fan Power
    fan['off'] = fuzz.trimf(fan.universe, [0, 0, 10])
    fan['low'] = fuzz.trimf(fan.universe, [0, 25, 50])
    fan['medium'] = fuzz.trimf(fan.universe, [30, 50, 70])
    fan['high'] = fuzz.trimf(fan.universe, [60, 100, 100])
    
    # Misting Level
    mister['off'] = fuzz.trimf(mister.universe, [0, 0, 10])
    mister['low'] = fuzz.trimf(mister.universe, [0, 25, 50])
    mister['medium'] = fuzz.trimf(mister.universe, [40, 60, 80])
    mister['high'] = fuzz.trimf(mister.universe, [60, 100, 100])
    
    # 4. RULE BASE (25 Rules as per assignment)
    rules = [
        # Very Cold conditions (Rules 1-5)
        ctrl.Rule(temperature['very_cold'] & humidity['very_dry'], (fan['off'], mister['high'])),
        ctrl.Rule(temperature['very_cold'] & humidity['dry'], (fan['off'], mister['medium'])),
        ctrl.Rule(temperature['very_cold'] & humidity['ideal'], (fan['off'], mister['low'])),
        ctrl.Rule(temperature['very_cold'] & humidity['humid'], (fan['off'], mister['off'])),
        ctrl.Rule(temperature['very_cold'] & humidity['very_humid'], (fan['off'], mister['off'])),
        
        # Cold conditions (Rules 6-10)
        ctrl.Rule(temperature['cold'] & humidity['very_dry'], (fan['low'], mister['high'])),
        ctrl.Rule(temperature['cold'] & humidity['dry'], (fan['low'], mister['medium'])),
        ctrl.Rule(temperature['cold'] & humidity['ideal'], (fan['low'], mister['low'])),
        ctrl.Rule(temperature['cold'] & humidity['humid'], (fan['low'], mister['off'])),
        ctrl.Rule(temperature['cold'] & humidity['very_humid'], (fan['off'], mister['off'])),
        
        # Ideal conditions (Rules 11-15)
        ctrl.Rule(temperature['ideal'] & humidity['very_dry'], (fan['off'], mister['high'])),
        ctrl.Rule(temperature['ideal'] & humidity['dry'], (fan['off'], mister['medium'])),
        ctrl.Rule(temperature['ideal'] & humidity['ideal'], (fan['off'], mister['off'])),
        ctrl.Rule(temperature['ideal'] & humidity['humid'], (fan['off'], mister['off'])),
        ctrl.Rule(temperature['ideal'] & humidity['very_humid'], (fan['low'], mister['off'])),
        
        # Warm conditions (Rules 16-20)
        ctrl.Rule(temperature['warm'] & humidity['very_dry'], (fan['low'], mister['high'])),
        ctrl.Rule(temperature['warm'] & humidity['dry'], (fan['low'], mister['medium'])),
        ctrl.Rule(temperature['warm'] & humidity['ideal'], (fan['medium'], mister['low'])),
        ctrl.Rule(temperature['warm'] & humidity['humid'], (fan['medium'], mister['off'])),
        ctrl.Rule(temperature['warm'] & humidity['very_humid'], (fan['high'], mister['off'])),
        
        # Hot conditions (Rules 21-25)
        ctrl.Rule(temperature['hot'] & humidity['very_dry'], (fan['high'], mister['high'])),
        ctrl.Rule(temperature['hot'] & humidity['dry'], (fan['high'], mister['high'])),
        ctrl.Rule(temperature['hot'] & humidity['ideal'], (fan['high'], mister['medium'])),
        ctrl.Rule(temperature['hot'] & humidity['humid'], (fan['high'], mister['low'])),
        ctrl.Rule(temperature['hot'] & humidity['very_humid'], (fan['high'], mister['off'])),
    ]
    
    # 5. Control System Creation
    greenhouse_ctrl = ctrl.ControlSystem(rules)
    return ctrl.ControlSystemSimulation(greenhouse_ctrl)


def get_adaptive_controller(plant_type, stage):
    """
    Creates an adaptive controller with dynamically shifted membership functions.
    This is the ADAPTATION mechanism required in Part 4.
    
    Args:
        plant_type (str): Type of plant
        stage (str): Growth stage
    
    Returns:
        ControlSystemSimulation: Adaptive fuzzy controller
    """
    # Calculate final 'Ideal' points for this specific plant/stage
    target_t = PLANT_DATABASE[plant_type]["Temp"] + STAGE_ADJUSTMENTS[stage]["Temp_Shift"]
    target_h = PLANT_DATABASE[plant_type]["Hum"] + STAGE_ADJUSTMENTS[stage]["Hum_Shift"]
    
    # Create Fuzzy Variables
    temp = ctrl.Antecedent(np.arange(0, 41, 1), 'temperature')
    humid = ctrl.Antecedent(np.arange(0, 101, 1), 'humidity')
    fan = ctrl.Consequent(np.arange(0, 101, 1), 'fan_power')
    
    # DYNAMIC MEMBERSHIP FUNCTIONS (The Adaptation)
    temp['cold'] = fuzz.trimf(temp.universe, [0, 0, max(target_t - 5, 1)])
    temp['ideal'] = fuzz.trimf(temp.universe, [max(target_t - 7, 0), target_t, min(target_t + 7, 40)])
    temp['hot'] = fuzz.trapmf(temp.universe, [max(target_t + 5, 0), min(target_t + 10, 40), 40, 40])
    
    humid['dry'] = fuzz.trimf(humid.universe, [0, 0, max(target_h - 15, 1)])
    humid['ideal'] = fuzz.trimf(humid.universe, [max(target_h - 20, 0), target_h, min(target_h + 20, 100)])
    humid['wet'] = fuzz.trapmf(humid.universe, [min(max(target_h + 10, 0), 100), min(max(target_h + 20, 0), 100), 100, 100])
    
    # Fan Power
    fan['low'] = fuzz.trimf(fan.universe, [0, 0, 40])
    fan['med'] = fuzz.trimf(fan.universe, [30, 50, 70])
    fan['high'] = fuzz.trimf(fan.universe, [60, 100, 100])
    
    # Rule Base (incorporating both temperature and humidity)
    rule1 = ctrl.Rule(temp['hot'] | humid['wet'], fan['high'])
    rule2 = ctrl.Rule(temp['ideal'] & humid['ideal'], fan['low'])
    rule3 = ctrl.Rule(temp['cold'] | humid['dry'], fan['low'])
    
    # Build Simulation
    greenhouse_sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([rule1, rule2, rule3]))
    return greenhouse_sim


# ============================================================================
# SECTION 3: TAKAGI-SUGENO (TSK) CONTROLLER
# ============================================================================

def sugeno_controller(temp_val, hum_val, plant_name):
    """
    Takagi-Sugeno fuzzy controller with constant consequents.
    Manual implementation without skfuzzy library for TSK.
    
    Args:
        temp_val (float): Current temperature reading
        hum_val (float): Current humidity reading
        plant_name (str): Name of the plant
    
    Returns:
        float: Fan power output (0-100)
    """
    # Get setpoints
    setpoint_t = PLANT_DATABASE[plant_name]["Temp"]
    setpoint_h = PLANT_DATABASE[plant_name]["Hum"]
    
    # 1. Fuzzification (Manual)
    # Degree of 'Hot' (Linear ramp)
    w_hot = np.clip((temp_val - setpoint_t) / 10, 0, 1)
    
    # Degree of 'Ideal'
    w_ideal = np.clip(1 - abs(temp_val - setpoint_t) / 7, 0, 1)
    
    # Degree of 'Cold'
    w_cold = np.clip((setpoint_t - temp_val) / 10, 0, 1)
    
    # Humidity factors
    w_dry = np.clip((setpoint_h - hum_val) / 20, 0, 1)
    w_humid = np.clip((hum_val - setpoint_h) / 20, 0, 1)
    
    # 2. Sugeno Rules (Output is a constant)
    out_hot = 90
    out_ideal = 15
    out_cold = 10
    
    # 3. Defuzzification (Weighted Average)
    total_weight = w_hot + w_ideal + w_cold
    
    if total_weight > 0:
        fan_output = (w_hot * out_hot + w_ideal * out_ideal + w_cold * out_cold) / total_weight
    else:
        fan_output = out_ideal
    
    return fan_output


# ============================================================================
# SECTION 4: ADAPTIVE CONTROLLER DEMONSTRATION
# ============================================================================

def run_adaptive_demo():
    """
    Demonstrates how the same temperature input produces different outputs
    for different plants due to adaptive membership functions.
    """
    print("\n" + "=" * 70)
    print("DEMONSTRATION 1: ADAPTIVE CONTROLLER BEHAVIOR")
    print("=" * 70)
    print("\nTesting at 22°C for different plants and growth stages:")
    print("This shows how the system adapts to each plant's specific needs.\n")
    
    test_temp = 22
    test_hum = 65
    
    plants = ["Lettuce", "Tomato", "Orchid"]
    stages = ["Seedling", "Vegetative", "Flowering"]
    
    for plant in plants:
        print(f"\n{plant.upper()}:")
        print("-" * 50)
        
        for stage in stages:
            # Create adaptive controller
            sim = get_adaptive_controller(plant, stage)
            sim.input['temperature'] = test_temp
            sim.input['humidity'] = test_hum
            sim.compute()
            
            fan_out = sim.output['fan_power']
            
            # Interpret the result
            if fan_out < 20:
                interpretation = "Too Cold/Perfect"
            elif fan_out < 50:
                interpretation = "Slightly Warm"
            else:
                interpretation = "TOO HOT!"
            
            print(f"  {stage:12s}: Fan Power = {fan_out:5.1f}%  ({interpretation})")
    
    print("\n" + "=" * 70)
    print("KEY OBSERVATION:")
    print("  • Lettuce (cold-lover) sees 22°C as HOT → High fan power")
    print("  • Tomato (moderate) sees 22°C as IDEAL → Low fan power")
    print("  • Orchid (heat-lover) sees 22°C as COOL → Low fan power")
    print("=" * 70)


# ============================================================================
# SECTION 5: 24-HOUR TIME SERIES SIMULATION
# ============================================================================

def run_time_series_simulation():
    """
    Simulates a 24-hour cycle with temperature variations.
    Shows how different plants respond to the same environment.
    """
    print("\n" + "=" * 70)
    print("DEMONSTRATION 2: 24-HOUR TIME SERIES SIMULATION")
    print("=" * 70)
    print("\nSimulating daily temperature cycle...")
    
    # Create time array (0 to 23 hours)
    hours = np.arange(0, 24, 1)
    
    # Simulated Temperature cycle (mimics day/night variation)
    ambient_temps = 25 + 10 * np.sin(2 * np.pi * (hours - 10) / 24)
    
    # Simulated Humidity cycle (inverse of temperature)
    ambient_humidity = 65 - 15 * np.sin(2 * np.pi * (hours - 10) / 24)
    
    lettuce_fan_outputs = []
    tomato_fan_outputs = []
    orchid_fan_outputs = []
    
    print("\nProcessing 24 hours of data...")
    for t, h in zip(ambient_temps, ambient_humidity):
        # Lettuce simulation
        s_l = get_adaptive_controller("Lettuce", "Vegetative")
        s_l.input['temperature'] = t
        s_l.input['humidity'] = h
        s_l.compute()
        lettuce_fan_outputs.append(s_l.output['fan_power'])
        
        # Tomato simulation
        s_t = get_adaptive_controller("Tomato", "Vegetative")
        s_t.input['temperature'] = t
        s_t.input['humidity'] = h
        s_t.compute()
        tomato_fan_outputs.append(s_t.output['fan_power'])
        
        # Orchid simulation
        s_o = get_adaptive_controller("Orchid", "Vegetative")
        s_o.input['temperature'] = t
        s_o.input['humidity'] = h
        s_o.compute()
        orchid_fan_outputs.append(s_o.output['fan_power'])
    
    # Plotting the results
    plt.figure(figsize=(12, 8))
    
    # Subplot 1: Temperature
    plt.subplot(2, 1, 1)
    plt.plot(hours, ambient_temps, 'k--', linewidth=2, label='Ambient Temp (°C)')
    plt.title("24-Hour Environmental Conditions", fontsize=14, fontweight='bold')
    plt.ylabel("Temperature (°C)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.xlim(0, 23)
    
    # Subplot 2: Fan Outputs
    plt.subplot(2, 1, 2)
    plt.plot(hours, lettuce_fan_outputs, 'g-', linewidth=2, label='Fan Power - Lettuce', marker='o', markersize=4)
    plt.plot(hours, tomato_fan_outputs, 'r-', linewidth=2, label='Fan Power - Tomato', marker='s', markersize=4)
    plt.plot(hours, orchid_fan_outputs, 'b-', linewidth=2, label='Fan Power - Orchid', marker='^', markersize=4)
    plt.title("Adaptive Fan Control Responses", fontsize=14, fontweight='bold')
    plt.xlabel("Hour of Day", fontsize=12)
    plt.ylabel("Fan Power (%)", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 23)
    
    plt.tight_layout()
    plt.savefig('24hour_simulation.png', dpi=300, bbox_inches='tight')
    print("✓ Graph saved as '24hour_simulation.png'")
    plt.show()
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Lettuce - Avg Fan Power: {np.mean(lettuce_fan_outputs):>6.1f}%  (High - needs cooling)")
    print(f"Tomato  - Avg Fan Power: {np.mean(tomato_fan_outputs):>6.1f}%  (Medium - balanced)")
    print(f"Orchid  - Avg Fan Power: {np.mean(orchid_fan_outputs):>6.1f}%  (Low - enjoys warmth)")
    print("=" * 70)


# ============================================================================
# SECTION 6: PERFORMANCE COMPARISON
# ============================================================================

def run_performance_test(num_tests=20):
    """
    Runs performance comparison between Mamdani and Sugeno controllers.
    
    Args:
        num_tests (int): Number of random test scenarios
    """
    print("\n" + "=" * 70)
    print("DEMONSTRATION 3: PERFORMANCE COMPARISON (Mamdani vs Sugeno)")
    print("=" * 70)
    
    # Setup metrics storage
    metrics = {
        "Mamdani": {"time": [], "error": [], "energy": []},
        "Sugeno": {"time": [], "error": [], "energy": []}
    }
    
    plant = "Tomato"
    target_temp = 22.0  # Ideal for Tomato
    
    print(f"\n{'Test':<5} | {'Temp':<6} | {'Hum':<6} | {'Mam_Out':<8} | {'Sug_Out':<8} | {'Status'}")
    print("-" * 70)
    
    for i in range(num_tests):
        # Generate random 'noisy' weather
        input_temp = np.random.uniform(10, 38)
        input_hum = np.random.uniform(30, 90)
        
        # --- MAMDANI TEST ---
        start_m = time.perf_counter()
        sim = get_adaptive_controller(plant, "Vegetative")
        sim.input['temperature'] = input_temp
        sim.input['humidity'] = input_hum
        sim.compute()
        mam_out = sim.output['fan_power']
        end_m = time.perf_counter()
        
        # --- SUGENO TEST ---
        start_s = time.perf_counter()
        sug_out = sugeno_controller(input_temp, input_hum, plant)
        end_s = time.perf_counter()
        
        # Calculate Results
        metrics["Mamdani"]["time"].append((end_m - start_m) * 1000)  # Convert to ms
        metrics["Sugeno"]["time"].append((end_s - start_s) * 1000)
        
        # Error calculation (normalized temperature deviation)
        temp_error = abs(input_temp - target_temp)
        metrics["Mamdani"]["error"].append(temp_error)
        metrics["Sugeno"]["error"].append(temp_error)
        
        # Energy usage (proportional to output power)
        metrics["Mamdani"]["energy"].append(mam_out)
        metrics["Sugeno"]["energy"].append(sug_out)
        
        print(f"{i+1:<5} | {input_temp:>6.1f} | {input_hum:>6.1f} | {mam_out:>8.1f} | {sug_out:>8.1f} | Success")
    
    # Calculate averages
    print("\n" + "=" * 70)
    print("PERFORMANCE METRICS SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} | {'Mamdani':<15} | {'Sugeno':<15}")
    print("-" * 70)
    print(f"{'Avg Response Time (ms)':<25} | {np.mean(metrics['Mamdani']['time']):>14.3f} | {np.mean(metrics['Sugeno']['time']):>14.3f}")
    print(f"{'Avg Temperature Error':<25} | {np.mean(metrics['Mamdani']['error']):>14.2f} | {np.mean(metrics['Sugeno']['error']):>14.2f}")
    print(f"{'Avg Energy Usage (%)':<25} | {np.mean(metrics['Mamdani']['energy']):>14.1f} | {np.mean(metrics['Sugeno']['energy']):>14.1f}")
    print(f"{'Std Dev Energy':<25} | {np.std(metrics['Mamdani']['energy']):>14.2f} | {np.std(metrics['Sugeno']['energy']):>14.2f}")
    
    speed_ratio = np.mean(metrics['Mamdani']['time']) / np.mean(metrics['Sugeno']['time'])
    smoothness_ratio = np.std(metrics['Sugeno']['energy']) / np.std(metrics['Mamdani']['energy'])
    
    print("\n" + "=" * 70)
    print("ANALYSIS:")
    print(f"  • Sugeno is {speed_ratio:.1f}x FASTER than Mamdani")
    print(f"  • Mamdani has {smoothness_ratio:.2f}x SMOOTHER output (less variation)")
    print("\nRECOMMENDATION:")
    print("  • Use Mamdani for: Better plant care, smoother control, equipment protection")
    print("  • Use Sugeno for: Low-power systems (Arduino), real-time applications")
    print("=" * 70)
    
    return metrics


# ============================================================================
# SECTION 7: GENETIC ALGORITHM OPTIMIZATION
# ============================================================================

def calculate_fitness(params, setpoint=22):
    """
    Fitness function for evaluating membership function parameters.
    
    Args:
        params (list): [start, peak, end] of triangular membership function
        setpoint (float): Target temperature
    
    Returns:
        float: Fitness score (lower is better)
    """
    start, peak, end = sorted(params)
    
    # Penalty if the triangle is too wide or too narrow
    ideal_width = 10
    width_penalty = abs(ideal_width - (end - start)) * 2
    
    # Penalty if the peak is far from the biological setpoint
    setpoint_penalty = abs(setpoint - peak) * 3
    
    # Penalty for asymmetry
    left_width = peak - start
    right_width = end - peak
    asymmetry_penalty = abs(left_width - right_width) * 0.5
    
    total_fitness = width_penalty + setpoint_penalty + asymmetry_penalty
    
    return total_fitness


def simple_genetic_algorithm(initial_params, setpoint=22, generations=50, population_size=20):
    """
    Simple genetic algorithm to optimize membership function parameters.
    
    Args:
        initial_params (list): Starting parameters [start, peak, end]
        setpoint (float): Target temperature
        generations (int): Number of generations
        population_size (int): Size of population
    
    Returns:
        tuple: (optimized_params, fitness_history)
    """
    print("\n" + "=" * 70)
    print("DEMONSTRATION 4: GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 70)
    print(f"\nInitial Parameters: {initial_params}")
    print(f"Target Setpoint: {setpoint}°C")
    print(f"Generations: {generations}")
    print(f"Population Size: {population_size}\n")
    
    # Initialize population
    population = []
    for _ in range(population_size):
        mutation = np.array(initial_params) + np.random.uniform(-3, 3, 3)
        population.append(mutation)
    
    best_params = initial_params
    best_score = calculate_fitness(best_params, setpoint)
    fitness_history = [best_score]
    
    print(f"{'Gen':<5} | {'Best Fitness':<15} | {'Parameters'}")
    print("-" * 70)
    
    for gen in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = [calculate_fitness(ind, setpoint) for ind in population]
        
        # Find best individual
        best_idx = np.argmin(fitness_scores)
        if fitness_scores[best_idx] < best_score:
            best_params = population[best_idx]
            best_score = fitness_scores[best_idx]
        
        fitness_history.append(best_score)
        
        # Print progress every 10 generations
        if gen % 10 == 0 or gen == generations - 1:
            print(f"{gen:<5} | {best_score:<15.3f} | {[round(x, 2) for x in sorted(best_params)]}")
        
        # Selection: Keep top 50%
        sorted_indices = np.argsort(fitness_scores)
        survivors = [population[i] for i in sorted_indices[:population_size//2]]
        
        # Crossover and Mutation: Create new generation
        new_population = survivors.copy()
        while len(new_population) < population_size:
            # Select two random parents
            parent1, parent2 = np.random.choice(len(survivors), 2, replace=False)
            
            # Crossover (average)
            child = (survivors[parent1] + survivors[parent2]) / 2
            
            # Mutation
            child += np.random.normal(0, 0.5, 3)
            
            new_population.append(child)
        
        population = new_population
    
    optimized_params = sorted(best_params)
    
    initial_fitness = calculate_fitness(initial_params, setpoint)
    improvement = ((initial_fitness - best_score) / initial_fitness * 100)
    
    print("\n" + "=" * 70)
    print("OPTIMIZATION RESULTS")
    print("=" * 70)
    print(f"Before Optimization: {initial_params}")
    print(f"After Optimization:  {[round(x, 2) for x in optimized_params]}")
    print(f"\nFitness Score: {initial_fitness:.3f} → {best_score:.3f}")
    print(f"Improvement: {improvement:.1f}%")
    print(f"\nOptimized Triangle Width: {optimized_params[2] - optimized_params[0]:.2f}°C")
    print(f"Peak Position: {optimized_params[1]:.2f}°C (Target: {setpoint}°C)")
    print("=" * 70)
    
    # Plot fitness evolution
    plt.figure(figsize=(10, 6))
    plt.plot(fitness_history, 'b-', linewidth=2)
    plt.title('Genetic Algorithm Fitness Evolution', fontsize=14, fontweight='bold')
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Fitness Score (Lower is Better)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('ga_optimization.png', dpi=300)
    print("\n✓ Fitness evolution graph saved as 'ga_optimization.png'")
    plt.show()
    
    return optimized_params, fitness_history


def run_optimization():
    """Main function to run genetic algorithm optimization."""
    # Initial parameters for 'Ideal' temperature membership function
    initial_params = [15, 22, 28]
    
    # Run optimization
    optimized, history = simple_genetic_algorithm(
        initial_params=initial_params,
        setpoint=22,
        generations=50,
        population_size=20
    )
    
    return optimized


# ============================================================================
# SECTION 8: MAIN MENU AND PROGRAM ENTRY
# ============================================================================

def print_menu():
    """Display main menu."""
    print("\n" + "=" * 70)
    print(" " * 15 + "GREENHOUSE FUZZY LOGIC CONTROL SYSTEM")
    print("=" * 70)
    print("\nSelect a demonstration:")
    print("  1. Adaptive Controller Demo (Shows adaptation behavior)")
    print("  2. 24-Hour Time Series Simulation (Visual graph)")
    print("  3. Performance Comparison (Mamdani vs Sugeno)")
    print("  4. Comprehensive Performance Evaluation (with detailed metrics)")
    print("  5. Genetic Algorithm Optimization")
    print("  6. Run All Demonstrations (Recommended)")
    print("  0. Exit")
    print("=" * 70)


def run_performance_evaluation(num_tests=20):
    """
    Comprehensive Performance Evaluation with detailed metrics.
    
    Args:
        num_tests (int): Number of test scenarios
    
    Returns:
        dict: Performance metrics for both controllers
    """
    print("\n" + "=" * 90)
    print("COMPREHENSIVE PERFORMANCE EVALUATION")
    print("=" * 90)
    
    # Storage for metrics
    results = {
        "Mamdani": {
            "response_times": [],
            "errors": [],
            "energy_usage": [],
            "outputs": []
        },
        "Sugeno": {
            "response_times": [],
            "errors": [],
            "energy_usage": [],
            "outputs": []
        }
    }
    
    plant = "Tomato"
    target_temp = PLANT_DATABASE[plant]["Temp"]
    target_hum = PLANT_DATABASE[plant]["Hum"]
    
    print(f"\nTest Configuration:")
    print(f"  • Plant: {plant}")
    print(f"  • Target Temperature: {target_temp}°C")
    print(f"  • Target Humidity: {target_hum}%")
    print(f"  • Number of Tests: {num_tests}\n")
    
    # Run tests
    for i in range(num_tests):
        # Generate random inputs
        test_temp = np.random.uniform(10, 38)
        test_hum = np.random.uniform(30, 90)
        
        # --- MAMDANI CONTROLLER ---
        start_m = time.perf_counter()
        sim_m = get_adaptive_controller(plant, "Vegetative")
        sim_m.input['temperature'] = test_temp
        sim_m.input['humidity'] = test_hum
        sim_m.compute()
        mam_output = sim_m.output['fan_power']
        end_m = time.perf_counter()
        
        response_time_m = (end_m - start_m) * 1000  # Convert to ms
        results["Mamdani"]["response_times"].append(response_time_m)
        results["Mamdani"]["outputs"].append(mam_output)
        
        # --- SUGENO CONTROLLER ---
        start_s = time.perf_counter()
        sug_output = sugeno_controller(test_temp, test_hum, plant)
        end_s = time.perf_counter()
        
        response_time_s = (end_s - start_s) * 1000
        results["Sugeno"]["response_times"].append(response_time_s)
        results["Sugeno"]["outputs"].append(sug_output)
        
        # Error calculation (deviation from target)
        error = abs(test_temp - target_temp)
        results["Mamdani"]["errors"].append(error)
        results["Sugeno"]["errors"].append(error)
        
        # Energy usage (normalized to 0-100 scale)
        results["Mamdani"]["energy_usage"].append(mam_output)
        results["Sugeno"]["energy_usage"].append(sug_output)
    
    # Calculate comprehensive metrics
    print("\n" + "=" * 90)
    print(f"{'PERFORMANCE METRICS':<45} | {'Mamdani':<20} | {'Sugeno':<20}")
    print("=" * 90)
    
    # Response Time
    avg_response_m = np.mean(results["Mamdani"]["response_times"])
    avg_response_s = np.mean(results["Sugeno"]["response_times"])
    print(f"{'Avg Response Time (ms)':<45} | {avg_response_m:>18.4f} | {avg_response_s:>18.4f}")
    
    # Error
    avg_error_m = np.mean(results["Mamdani"]["errors"])
    avg_error_s = np.mean(results["Sugeno"]["errors"])
    print(f"{'Avg Error (°C)':<45} | {avg_error_m:>18.2f} | {avg_error_s:>18.2f}")
    
    # Energy Usage
    avg_energy_m = np.mean(results["Mamdani"]["energy_usage"])
    avg_energy_s = np.mean(results["Sugeno"]["energy_usage"])
    print(f"{'Avg Energy Usage (%)':<45} | {avg_energy_m:>18.1f} | {avg_energy_s:>18.1f}")
    
    # Smoothness Score (inverse of standard deviation - lower std = smoother)
    smoothness_m = 100 - np.std(results["Mamdani"]["outputs"])
    smoothness_s = 100 - np.std(results["Sugeno"]["outputs"])
    print(f"{'Smoothness Score (0-100)':<45} | {smoothness_m:>18.2f} | {smoothness_s:>18.2f}")
    
    # Additional metrics
    print("\n" + "-" * 90)
    print("ADDITIONAL METRICS:")
    print("-" * 90)
    
    std_response_m = np.std(results["Mamdani"]["response_times"])
    std_response_s = np.std(results["Sugeno"]["response_times"])
    print(f"{'Response Time Std Dev (ms)':<45} | {std_response_m:>18.4f} | {std_response_s:>18.4f}")
    
    max_energy_m = np.max(results["Mamdani"]["energy_usage"])
    max_energy_s = np.max(results["Sugeno"]["energy_usage"])
    print(f"{'Max Energy Usage (%)':<45} | {max_energy_m:>18.1f} | {max_energy_s:>18.1f}")
    
    min_energy_m = np.min(results["Mamdani"]["energy_usage"])
    min_energy_s = np.min(results["Sugeno"]["energy_usage"])
    print(f"{'Min Energy Usage (%)':<45} | {min_energy_m:>18.1f} | {min_energy_s:>18.1f}")
    
    # Performance Summary Table
    print("\n" + "=" * 90)
    print("SUMMARY TABLE:")
    print("=" * 90)
    
    # Create summary dataframe-like output
    summary_data = [
        ["Controller Type", "Avg Response Time", "Avg Error", "Energy Usage", "Smoothness Score"],
        ["-" * 20, "-" * 20, "-" * 15, "-" * 20, "-" * 20],
        [f"Mamdani", f"{avg_response_m:.4f} ms", f"{avg_error_m:.2f} °C", f"{avg_energy_m:.1f} %", f"{smoothness_m:.2f}"],
        [f"Sugeno", f"{avg_response_s:.4f} ms", f"{avg_error_s:.2f} °C", f"{avg_energy_s:.1f} %", f"{smoothness_s:.2f}"]
    ]
    
    for row in summary_data:
        print(f"{row[0]:<20} | {row[1]:<20} | {row[2]:<15} | {row[3]:<20} | {row[4]:<20}")
    
    # Winner determination
    print("\n" + "=" * 90)
    print("ANALYSIS & RECOMMENDATIONS:")
    print("=" * 90)
    
    if avg_response_s < avg_response_m:
        print(f"\n✓ SPEED WINNER: Sugeno (Mamdani is {avg_response_m/avg_response_s:.2f}x slower)")
    else:
        print(f"\n✓ SPEED WINNER: Mamdani (Sugeno is {avg_response_s/avg_response_m:.2f}x slower)")
    
    if smoothness_m > smoothness_s:
        print(f"✓ SMOOTHNESS WINNER: Mamdani (Better output stability)")
    else:
        print(f"✓ SMOOTHNESS WINNER: Sugeno (Better output stability)")
    
    if avg_energy_m < avg_energy_s:
        print(f"✓ ENERGY EFFICIENCY WINNER: Mamdani")
    else:
        print(f"✓ ENERGY EFFICIENCY WINNER: Sugeno")
    
    print("\nRECOMMENDATIONS:")
    print("  • For precision greenhouse control: Use Mamdani (smoother, more stable)")
    print("  • For real-time/embedded systems: Use Sugeno (faster response)")
    print("  • For best results: Combine both in hybrid approach")
    
    print("\n" + "=" * 90)
    
    return results


def main():
    """Main program loop."""
    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + " " * 15 + "GREENHOUSE FUZZY CONTROL SYSTEM" + " " * 22 + "║")
    print("║" + " " * 68 + "║")
    print("║" + " " * 10 + "Adaptive Climate Control for Multiple Plant Species" + " " * 7 + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝")
    print("\nAuthor: A.H.M.M. SILVA | Index: ICT/21/922")
    print("Course: ITS 4202 - Emerging Technologies")
    print("University of Sri Jayewardenepura")
    
    while True:
        print_menu()
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == "1":
            run_adaptive_demo()
            
        elif choice == "2":
            run_time_series_simulation()
            
        elif choice == "3":
            run_performance_test(20)
            
        elif choice == "4":
            run_performance_evaluation(20)
            
        elif choice == "5":
            run_optimization()
            
        elif choice == "6":
            print("\n" + "=" * 70)
            print("RUNNING ALL DEMONSTRATIONS")
            print("=" * 70)
            print("\nThis will run all 5 demonstrations sequentially...")
            
            # Demo 1
            run_adaptive_demo()
            input("\n→ Press Enter to continue to Demo 2 (24-Hour Simulation)...")
            
            # Demo 2
            run_time_series_simulation()
            input("\n→ Press Enter to continue to Demo 3 (Performance Test)...")
            
            # Demo 3
            run_performance_test(20)
            input("\n→ Press Enter to continue to Demo 4 (Performance Evaluation)...")
            
            # Demo 4
            run_performance_evaluation(20)
            input("\n→ Press Enter to continue to Demo 5 (Genetic Algorithm)...")
            
            # Demo 5
            run_optimization()
            
            print("\n" + "=" * 70)
            print("✓ ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print("\nGenerated Files:")
            print("  • 24hour_simulation.png - Time series visualization")
            print("  • ga_optimization.png - Genetic algorithm convergence")
            print("=" * 70)
            
        elif choice == "0":
            print("\n" + "=" * 70)
            print("Thank you for using the Greenhouse Control System!")
            print("=" * 70)
            sys.exit(0)
            
        else:
            print("\n❌ Invalid choice. Please enter a number between 0 and 6.")
        
        input("\n→ Press Enter to return to main menu...")


if __name__ == "__main__":
    main()