"""
===============================================================================
GREENHOUSE FUZZY LOGIC CONTROL SYSTEM - GUI INTERFACE
===============================================================================
Real-time interactive simulation with graphical user interface.

Author: A.H.M.M. SILVA
Index: ICT/21/922
Course: ITS 4202 - Emerging Technologies
University of Sri Jayewardenepura
===============================================================================
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import time
from greenhouse_control_system import (
    get_adaptive_controller, 
    sugeno_controller,
    PLANT_DATABASE,
    STAGE_ADJUSTMENTS
)


class GreenhouseGUI:
    def __init__(self, root):
        """Initialize the GUI application."""
        self.root = root
        self.root.title("Greenhouse Fuzzy Control System - Live Simulation")
        self.root.geometry("1400x900")
        self.root.configure(bg="#f0f0f0")
        
        # Simulation state
        self.running = False
        self.simulation_data = {
            "time": [],
            "temperature": [],
            "humidity": [],
            "mamdani_output": [],
            "sugeno_output": []
        }
        self.max_points = 100  # Keep last 100 data points
        
        # Current values
        self.current_temp = 22.0
        self.current_hum = 60.0
        self.selected_plant = "Tomato"
        self.selected_stage = "Vegetative"
        
        # Create UI
        self.create_ui()
        
    def create_ui(self):
        """Create the user interface."""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel: Controls
        left_panel = ttk.LabelFrame(main_frame, text="Controls", padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        
        # Plant selection
        ttk.Label(left_panel, text="Plant Type:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.plant_var = tk.StringVar(value="Tomato")
        plant_combo = ttk.Combobox(
            left_panel, 
            textvariable=self.plant_var,
            values=list(PLANT_DATABASE.keys()),
            state="readonly",
            width=15
        )
        plant_combo.pack(fill=tk.X, pady=5)
        plant_combo.bind("<<ComboboxSelected>>", self.on_plant_changed)
        
        # Growth stage selection
        ttk.Label(left_panel, text="Growth Stage:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.stage_var = tk.StringVar(value="Vegetative")
        stage_combo = ttk.Combobox(
            left_panel,
            textvariable=self.stage_var,
            values=list(STAGE_ADJUSTMENTS.keys()),
            state="readonly",
            width=15
        )
        stage_combo.pack(fill=tk.X, pady=5)
        
        # Separator
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        # Temperature control
        ttk.Label(left_panel, text="Temperature Control", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        
        # Create label BEFORE scale to avoid callback before initialization
        self.temp_label = ttk.Label(left_panel, text="Temperature: 22.0°C", font=("Arial", 9))
        self.temp_label.pack(anchor=tk.W)
        
        self.temp_scale = ttk.Scale(
            left_panel,
            from_=0,
            to=40,
            orient=tk.HORIZONTAL,
            command=self.on_temp_changed
        )
        self.temp_scale.set(22)
        self.temp_scale.pack(fill=tk.X, pady=5)
        
        # Humidity control
        ttk.Label(left_panel, text="Humidity Control", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(10, 0))
        
        # Create label BEFORE scale to avoid callback before initialization
        self.hum_label = ttk.Label(left_panel, text="Humidity: 60.0%", font=("Arial", 9))
        self.hum_label.pack(anchor=tk.W)
        
        self.hum_scale = ttk.Scale(
            left_panel,
            from_=20,
            to=100,
            orient=tk.HORIZONTAL,
            command=self.on_hum_changed
        )
        self.hum_scale.set(60)
        self.hum_scale.pack(fill=tk.X, pady=5)
        
        # Separator
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        # Control buttons
        ttk.Label(left_panel, text="Simulation Control", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        
        button_frame = ttk.Frame(left_panel)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.start_btn = ttk.Button(button_frame, text="▶ Start", command=self.start_simulation)
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", command=self.pause_simulation, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        self.stop_btn = ttk.Button(button_frame, text="⏹ Stop", command=self.stop_simulation, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        reset_btn = ttk.Button(button_frame, text="↻ Reset", command=self.reset_simulation)
        reset_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        # Separator
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        # Statistics panel
        ttk.Label(left_panel, text="Current Outputs", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        
        stats_frame = ttk.LabelFrame(left_panel, text="Mamdani Controller", padding=5)
        stats_frame.pack(fill=tk.X, pady=5)
        
        self.mam_label = ttk.Label(stats_frame, text="Fan Power: -- %", font=("Arial", 9, "bold"))
        self.mam_label.pack(anchor=tk.W)
        
        self.mam_status = ttk.Label(stats_frame, text="Status: --", font=("Arial", 9), foreground="gray")
        self.mam_status.pack(anchor=tk.W)
        
        stats_frame2 = ttk.LabelFrame(left_panel, text="Sugeno Controller", padding=5)
        stats_frame2.pack(fill=tk.X, pady=5)
        
        self.sug_label = ttk.Label(stats_frame2, text="Fan Power: -- %", font=("Arial", 9, "bold"))
        self.sug_label.pack(anchor=tk.W)
        
        self.sug_status = ttk.Label(stats_frame2, text="Status: --", font=("Arial", 9), foreground="gray")
        self.sug_status.pack(anchor=tk.W)
        
        # Info panel
        ttk.Separator(left_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)
        
        info_frame = ttk.LabelFrame(left_panel, text="Plant Info", padding=5)
        info_frame.pack(fill=tk.X, pady=5)
        
        self.info_label = ttk.Label(info_frame, text="", font=("Arial", 8), justify=tk.LEFT)
        self.info_label.pack(anchor=tk.NW, fill=tk.BOTH)
        
        # Right panel: Visualization
        right_panel = ttk.LabelFrame(main_frame, text="Real-Time Simulation", padding=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.ax1 = self.fig.add_subplot(2, 1, 1)
        self.ax2 = self.fig.add_subplot(2, 1, 2)
        
        # Embed matplotlib in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize plots
        self.update_plant_info()
        self.init_plots()
        
    def init_plots(self):
        """Initialize the plot displays."""
        self.ax1.clear()
        self.ax1.set_title("Temperature & Humidity Input", fontsize=10, fontweight='bold')
        self.ax1.set_xlabel("Time (samples)")
        self.ax1.set_ylabel("Value")
        self.ax1.grid(True, alpha=0.3)
        self.ax1.set_ylim(0, 100)
        
        self.ax2.clear()
        self.ax2.set_title("Controller Outputs (Fan Power)", fontsize=10, fontweight='bold')
        self.ax2.set_xlabel("Time (samples)")
        self.ax2.set_ylabel("Fan Power (%)")
        self.ax2.grid(True, alpha=0.3)
        self.ax2.set_ylim(0, 100)
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def on_temp_changed(self, value):
        """Handle temperature slider change."""
        self.current_temp = float(value)
        self.temp_label.config(text=f"Temperature: {self.current_temp:.1f}°C")
        self.update_simulation_step()
        
    def on_hum_changed(self, value):
        """Handle humidity slider change."""
        self.current_hum = float(value)
        self.hum_label.config(text=f"Humidity: {self.current_hum:.1f}%")
        self.update_simulation_step()
        
    def on_plant_changed(self, event=None):
        """Handle plant selection change."""
        self.selected_plant = self.plant_var.get()
        self.update_plant_info()
        self.update_simulation_step()
        
    def update_plant_info(self):
        """Update plant information display."""
        plant = self.selected_plant
        stage = self.stage_var.get()
        
        base_temp = PLANT_DATABASE[plant]["Temp"] + STAGE_ADJUSTMENTS[stage]["Temp_Shift"]
        base_hum = PLANT_DATABASE[plant]["Hum"] + STAGE_ADJUSTMENTS[stage]["Hum_Shift"]
        
        info_text = f"Plant: {plant}\n"
        info_text += f"Stage: {stage}\n"
        info_text += f"Ideal Temp: {base_temp}°C\n"
        info_text += f"Ideal Hum: {base_hum}%"
        
        self.info_label.config(text=info_text)
        
    def update_simulation_step(self):
        """Update simulation with current inputs."""
        if not self.running:
            return
            
        try:
            # Get adaptive controller
            sim = get_adaptive_controller(self.selected_plant, self.stage_var.get())
            sim.input['temperature'] = self.current_temp
            sim.input['humidity'] = self.current_hum
            sim.compute()
            mam_output = sim.output['fan_power']
            
            # Get Sugeno output
            sug_output = sugeno_controller(self.current_temp, self.current_hum, self.selected_plant)
            
            # Store data
            self.simulation_data["time"].append(len(self.simulation_data["time"]))
            self.simulation_data["temperature"].append(self.current_temp)
            self.simulation_data["humidity"].append(self.current_hum)
            self.simulation_data["mamdani_output"].append(mam_output)
            self.simulation_data["sugeno_output"].append(sug_output)
            
            # Keep only last max_points
            for key in self.simulation_data:
                if len(self.simulation_data[key]) > self.max_points:
                    self.simulation_data[key].pop(0)
            
            # Update displays
            self.update_displays(mam_output, sug_output)
            self.update_plots()
            
        except Exception as e:
            messagebox.showerror("Simulation Error", f"Error: {str(e)}")
            self.stop_simulation()
            
    def update_displays(self, mam_output, sug_output):
        """Update output displays."""
        # Mamdani
        self.mam_label.config(text=f"Fan Power: {mam_output:.1f} %")
        
        if mam_output < 20:
            status = "✓ Off/Low"
            fg = "green"
        elif mam_output < 50:
            status = "◐ Medium"
            fg = "orange"
        else:
            status = "● High"
            fg = "red"
        
        self.mam_status.config(text=f"Status: {status}", foreground=fg)
        
        # Sugeno
        self.sug_label.config(text=f"Fan Power: {sug_output:.1f} %")
        
        if sug_output < 20:
            status = "✓ Off/Low"
            fg = "green"
        elif sug_output < 50:
            status = "◐ Medium"
            fg = "orange"
        else:
            status = "● High"
            fg = "red"
        
        self.sug_status.config(text=f"Status: {status}", foreground=fg)
        
    def update_plots(self):
        """Update the real-time plots."""
        self.ax1.clear()
        self.ax1.set_title("Temperature & Humidity Input", fontsize=10, fontweight='bold')
        self.ax1.set_xlabel("Time (samples)")
        self.ax1.set_ylabel("Value")
        self.ax1.grid(True, alpha=0.3)
        
        if self.simulation_data["time"]:
            time_data = self.simulation_data["time"]
            self.ax1.plot(time_data, self.simulation_data["temperature"], 'r-', label='Temperature (°C)', linewidth=2)
            self.ax1.plot(time_data, self.simulation_data["humidity"], 'b-', label='Humidity (%)', linewidth=2)
            self.ax1.set_ylim(0, 100)
            self.ax1.legend(loc='upper left')
        
        self.ax2.clear()
        self.ax2.set_title("Controller Outputs (Fan Power)", fontsize=10, fontweight='bold')
        self.ax2.set_xlabel("Time (samples)")
        self.ax2.set_ylabel("Fan Power (%)")
        self.ax2.grid(True, alpha=0.3)
        
        if self.simulation_data["time"]:
            time_data = self.simulation_data["time"]
            self.ax2.plot(time_data, self.simulation_data["mamdani_output"], 'g-', label='Mamdani', linewidth=2)
            self.ax2.plot(time_data, self.simulation_data["sugeno_output"], 'purple', label='Sugeno', linewidth=2)
            self.ax2.set_ylim(0, 100)
            self.ax2.legend(loc='upper left')
        
        self.fig.tight_layout()
        self.canvas.draw()
        
    def start_simulation(self):
        """Start the simulation."""
        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.pause_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.NORMAL)
        
        # Start automatic update thread
        self.simulation_thread = threading.Thread(target=self.simulation_loop, daemon=True)
        self.simulation_thread.start()
        
    def simulation_loop(self):
        """Run the simulation loop in a separate thread."""
        while self.running:
            self.update_simulation_step()
            time.sleep(0.5)  # Update every 500ms
            
    def pause_simulation(self):
        """Pause the simulation."""
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.pause_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        
    def stop_simulation(self):
        """Stop the simulation."""
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.pause_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.DISABLED)
        
    def reset_simulation(self):
        """Reset the simulation."""
        self.stop_simulation()
        
        # Clear data
        self.simulation_data = {
            "time": [],
            "temperature": [],
            "humidity": [],
            "mamdani_output": [],
            "sugeno_output": []
        }
        
        # Reset displays
        self.mam_label.config(text="Fan Power: -- %")
        self.mam_status.config(text="Status: --", foreground="gray")
        self.sug_label.config(text="Fan Power: -- %")
        self.sug_status.config(text="Status: --", foreground="gray")
        
        # Redraw empty plots
        self.init_plots()
        
        messagebox.showinfo("Reset", "Simulation reset successfully!")


def main():
    """Main entry point for the GUI application."""
    root = tk.Tk()
    app = GreenhouseGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
