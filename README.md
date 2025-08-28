# PIML Simulation of Flow Around a Stanford Bunny

This project uses a Physics-Informed Machine Learning (PIML) model to solve the 2D incompressible Navier-Stokes equations. The goal is to simulate the velocity and pressure fields of a fluid flow around a 2D cross-section of the Stanford Bunny.

## Implementations

The repository includes two main Python scripts for the simulation:

- `NavierStokesPinnSteady.py`: For steady-state flow simulations.
- `NavierStokesPinnTimeDependent.py`: For time-dependent flow simulations.

## Simulation Results

The following image shows the results of the steady-state simulation, visualizing the u-velocity, v-velocity, pressure, and overall flow field around the bunny.

![Steady State Flow Solution](docs/bunny_flow_steady_solution.png)
