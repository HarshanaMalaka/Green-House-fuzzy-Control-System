# Greenhouse Fuzzy Control System - GUI Interface

## Overview
The GUI interface provides real-time interactive simulation of the greenhouse fuzzy control system with live visualization and control.

## Features

### 1. **Interactive Controls**
- **Plant Type Selection**: Choose from Tomato, Lettuce, or Orchid
- **Growth Stage Selection**: Select Seedling, Vegetative, or Flowering stage
- **Temperature Slider**: Adjust ambient temperature (0-40°C)
- **Humidity Slider**: Adjust ambient humidity (20-100%)

### 2. **Real-Time Monitoring**
- **Mamdani Controller Output**: Displays fan power percentage and status
- **Sugeno Controller Output**: Displays fan power percentage and status
- **Plant Information**: Shows ideal temperature and humidity for selected plant

### 3. **Live Visualization**
- **Input Graph**: Real-time plot of temperature and humidity inputs
- **Output Graph**: Real-time plot of both controller outputs
- **Automatic Scaling**: Graphs adjust to show last 100 data points

### 4. **Simulation Controls**
- **▶ Start**: Begin the live simulation
- **⏸ Pause**: Pause the simulation without losing data
- **⏹ Stop**: Stop the simulation
- **↻ Reset**: Clear all data and reset to initial state

### 5. **Status Indicators**
- **Green (✓)**: Low output (cooling/stable)
- **Orange (◐)**: Medium output (partial activation)
- **Red (●)**: High output (full activation needed)

## How to Use

### Running the GUI
```bash
python gui_simulation.py
```

### Step-by-Step Simulation
1. **Select Plant Type** - Choose from the dropdown menu
2. **Select Growth Stage** - Choose appropriate stage
3. **Adjust Inputs** - Use sliders to set temperature and humidity
4. **Start Simulation** - Click the "▶ Start" button
5. **Monitor Output** - Watch real-time controller responses
6. **Analyze Graphs** - Compare Mamdani vs Sugeno outputs

### Manual Control Mode (Pause)
1. Click **⏸ Pause** to stop automatic updates
2. Manually adjust sliders to test specific scenarios
3. The outputs will update immediately on each slider change
4. Click **▶ Start** to resume automatic simulation

## Understanding the Output

### Fan Power Status
- **0-20%**: Cooling is off or minimal (green indicator)
- **20-50%**: Partial cooling (orange indicator)
- **50-100%**: Full cooling needed (red indicator)

### Controller Comparison
- **Mamdani**: Produces smoother, more gradual changes
- **Sugeno**: Produces faster, more discrete changes

## Example Scenarios

### Scenario 1: Cold Lettuce
- Plant: Lettuce
- Stage: Vegetative
- Ideal: 15°C, 70%
- Action: Set temp to 10°C → See high misting activation

### Scenario 2: Hot Tomato
- Plant: Tomato
- Stage: Vegetative
- Ideal: 22°C, 60%
- Action: Set temp to 35°C → See high fan activation

### Scenario 3: Orchid Humidity
- Plant: Orchid
- Stage: Flowering
- Ideal: 24°C, 70%
- Action: Set temp to 24°C, humidity to 30% → See misting increase

## Tips for Best Results

1. **One Variable at a Time**: Change one parameter at a time to see clear effects
2. **Observe Transitions**: Watch how outputs transition smoothly (Mamdani) vs quickly (Sugeno)
3. **Compare Controllers**: Use pause mode to compare outputs at the same conditions
4. **Note Plant Differences**: Same temperature produces different outputs for different plants
5. **Check Ideal Values**: Plant info panel shows target values for reference

## Technical Details

- **Update Frequency**: Simulation updates every 500ms
- **Data Points**: Last 100 samples displayed on graphs
- **Controllers**: Live integration with Mamdani and Sugeno fuzzy logic systems
- **Real-Time Processing**: All calculations done in separate thread to prevent UI freezing

## Troubleshooting

### GUI won't start
- Ensure matplotlib is installed: `pip install matplotlib`
- Check that greenhouse_control_system.py is in the same directory

### Simulation runs too fast/slow
- Edit the sleep time in `simulation_loop()` function (currently 0.5 seconds)

### No data appearing on graphs
- Click "▶ Start" to begin data collection
- Wait a few seconds for data to accumulate

## Files Generated
- `gui_simulation.py` - Main GUI application

## Author
A.H.M.M. SILVA | Index: ICT/21/922
Course: ITS 4202 - Emerging Technologies
University of Sri Jayewardenepura
