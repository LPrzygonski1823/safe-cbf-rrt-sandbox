# Safe-CBF-RRT* Algorithm Sandbox

This repository contains the Python sandbox environment for testing and evaluating the **Safe-CBF-RRT*** motion planning algorithm. It integrates standard Rapidly-Exploring Random Tree Star (RRT*) with Control Barrier Functions (CBF) derived from a Poisson Safety Field (PSF).

This sandbox serves as the algorithmic proving ground before the final C++ implementation as a Global Planner plugin for ROS2 (Nav2) on the ROSBOT XL platform.

---

## Quick Start Guide

To run the simulations from scratch, follow these steps:

**1. Clone the repository and navigate to the sandbox directory:**

```bash
git clone <your-repo-url>
cd <your-sandbox-directory>

```

**2. Install required dependencies:**
Ensure you have Python 3 installed, then install the required numerical and vision libraries:

```bash
pip install numpy scipy opencv-python pyyaml matplotlib

```

**3. Run the static simulation & metrics generation:**
This script runs both standard RRT* and Safe-CBF-RRT*, calculates performance metrics (Path Length, Mean Safety $h$, Rejection Ratio), and displays a Matplotlib comparison chart.

```bash
python sandbox_main.py

```

**4. Run the live visualization:**
This script provides an interactive OpenCV window showing the RRT* tree expanding in real-time over the Poisson Safety heatmap.

```bash
python live_sandbox.py

```

*(Note: When the standard RRT* finishes in the live view, press **ANY KEY** with the image window focused to start the Safe-CBF-RRT* run).*

---

## File Structure and Overview

* **`occupancy_map.py`**: Loads static ROS2 maps (YAML + PGM). It handles pixel-to-metric conversions and basic collision checking (Bresenham-like line-of-sight).
* **`poisson_safety_field.py`**: The mathematical core. It computes the Poisson Safety Field (PSF) by solving the Poisson equation using sparse matrices (`scipy.sparse`). It uses distance transforms to approximate the Laplace vector field and provides the scalar safety potential $h(x)$ and its metric gradients.
* **`safe_cbf_rrt.py`**: The planner logic. Implements the RRT* algorithm combined with discrete CBF edge validation and a safety-weighted cost function.
* **`sandbox_main.py`**: Execution script for headless benchmarking. Generates the final comparison plots and prints metrics to the console.
* **`live_sandbox.py`**: Execution script for real-time visualization of the tree expansion using OpenCV.

---

## Modifiable Parameters

You can tune the algorithm's behavior by modifying the parameters passed to the `SafeCBFRRTStar` constructor in the `main` scripts:

* **`target_speed_ms` ($v$)**: The assumed constant velocity of the robot (in m/s) along a sampled edge. **Crucial:** Lower speeds relax the CBF constraint, allowing the robot to pass through narrower, riskier corridors.
* **`kappa` ($\kappa$)**: The CBF tuning parameter (in 1/s). Higher values make the filter less conservative, allowing the robot to approach obstacles more aggressively. Lower values force a wider safety margin.
* **`safety_weight` ($c$)**: Balances the cost function $J = c \cdot L + (1-c) \cdot \frac{1}{\bar{h}}$. A value of `1.0` optimizes purely for the shortest path. A value of `0.0` optimizes purely for maximum safety. Suggested practical range: `0.7 - 0.9`.
* **`step_size_px`**: The maximum extension length of a new tree branch. Larger values speed up planning but may jump over valid narrow passages.
* **`num_samples`** (in `is_edge_cbf_safe`): The number of points checked along a single edge to validate the CBF condition. Lower values (e.g., 5) speed up computation; higher values improve collision/safety accuracy.
* **`goal_bias`**: The probability (e.g., 0.10 for 10%) of sampling the exact goal coordinates instead of a random point, guiding the tree toward the objective.

---

## Why Safe-CBF-RRT*? (Advantages over Standard Nav2 Planners)

While ROS2 Nav2 provides excellent navigation using costmap inflation and local controllers (like DWB or MPPI), this algorithm offers distinct, mathematically rigorous advantages:

1. **Provable Safety vs. Heuristics:** Standard Nav2 inflation relies on cost weights that local controllers *try* to minimize. CBF provides a strict mathematical barrier (set invariance) guaranteeing the robot will not enter unsafe states given its dynamics.
2. **Harmonic Smoothness:** Standard costmaps often create sharp ridges (Voronoi diagrams) leading to zigzagging paths. The Poisson Safety Field is naturally smooth and differentiable, acting like water flowing around rocks, gently guiding the robot away from obstacles.
3. **Dynamic Coupling:** Standard global planners (A*, Dijkstra) evaluate spatial safety statically. Safe-CBF-RRT* evaluates safety based on the robot's *speed*. A narrow corridor might be rejected at 1.5 m/s but safely accepted if the robot slows down to 0.3 m/s.
4. **Offloading the Local Controller:** By delivering a path that is already topologically optimized for safety, the local controller avoids getting stuck in local minima, drastically increasing the system's overall reliability in cluttered environments.

---

## Sandbox vs. ROS2 Implementation Differences

This Python sandbox is an idealized environment. When transitioning this logic to the ROSBOT XL in ROS2, several architectural differences apply:

* **Performance (Python vs. C++):** Python is significantly slower due to the heavy interpolation and math inside the RRT* rewiring loops. The final ROS2 Global Planner should be written in C++ to achieve real-time performance (sub-second planning times).
* **Map Representation (No Inflation here):** In this sandbox, obstacles are treated as raw pixels. In ROS2, the planner will subscribe to the `global_costmap`, which already includes an inflation layer based on the robot's physical radius. The PSF will build on top of this inflation to provide smooth topological gradients.
* **Kinematics:** The RRT* algorithm generates straight line segments. While ROSBOT XL with Mecanum wheels is holonomic and can follow these paths decently, in a production environment, the raw RRT* path should be smoothed (e.g., via B-Splines) before being sent to the Nav2 local controller.

---

## Author

**Łukasz Przygoński**

## Bibliography

* **Maciej Różewicz**, *"RRT* Motion Planning with Control Barrier Function Safety Derived from Poisson Fields"*. (Core methodology for the Poisson Safety Field and discrete CBF validation integrated into sampling-based planners).