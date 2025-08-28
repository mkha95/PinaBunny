#!/usr/bin/env python
"""
Steady-State Navier-Stokes Equations Solver using Physics-Informed Neural Networks (PINNs)
around Stanford Bunny Geometry

This script solves the 2D steady-state incompressible Navier-Stokes equations:
- Momentum equations: u·∇u = -∇p/ρ + ν∇²u
- Continuity equation: ∇·u = 0

Domain: 2D domain around Stanford Bunny with appropriate boundary conditions.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from pina import Condition, LabelTensor
from pina.problem import SpatialProblem
from pina.domain import CartesianDomain, Union
from pina.equation import Equation, FixedValue
from pina.operator import grad, div, laplacian, advection
from pina.model import FeedForward
from pina.solver import PINN
from pina.trainer import Trainer
from pina.callback import MetricTracker
from scipy.spatial.distance import cdist
from scipy.optimize import minimize


class NavierStokesBunnySteadyProblem(SpatialProblem):
    """
    2D Steady-State Incompressible Navier-Stokes Problem around Stanford Bunny

    Equations:
    1. Momentum (x): u∂u/∂x + v∂u/∂y = -∂p/∂x + ν(∂²u/∂x² + ∂²u/∂y²)
    2. Momentum (y): u∂v/∂x + v∂v/∂y = -∂p/∂y + ν(∂²v/∂x² + ∂²v/∂y²)
    3. Continuity: ∂u/∂x + ∂v/∂y = 0

    Variables: u (x-velocity), v (y-velocity), p (pressure)
    Parameters: ν (kinematic viscosity), Re (Reynolds number)
    Domain: Stanford Bunny geometry in [-1.5, 1.5]²
    """

    # Problem parameters
    nu = 0.01  # Kinematic viscosity
    u_inlet = 1.0  # Inlet velocity

    # Define output variables
    output_variables = ["u", "v", "p"]

    # Load Stanford Bunny geometry
    @staticmethod
    def load_bunny_contour():
        """Load Stanford Bunny 2D contour from 3D mesh"""
        try:
            mesh = trimesh.load_mesh("./stanford_bunny.obj")
            slice_2d = mesh.section(plane_origin=[0, 0, 0.0], plane_normal=[0, 0, 1])

            if slice_2d is not None and hasattr(slice_2d, 'entities'):
                # Get the largest closed contour
                largest_entity = None
                max_length = 0

                for entity in slice_2d.entities:
                    if hasattr(entity, 'length'):
                        try:
                            # Try different ways to get length
                            if callable(entity.length):
                                try:
                                    entity_length = entity.length(slice_2d.vertices)
                                except:
                                    entity_length = entity.length()
                            else:
                                entity_length = entity.length

                            if entity_length > max_length:
                                max_length = entity_length
                                largest_entity = entity
                        except:
                            continue

                if largest_entity is not None:
                    points = largest_entity.discrete(slice_2d.vertices)
                    # Scale and center the bunny
                    points = points * 3.0  # Scale up
                    points = points - np.mean(points, axis=0)  # Center
                    return points[:, :2]  # Return 2D points

        except Exception as e:
            print(f"Warning: Could not load bunny mesh: {e}")
            print("Using circular approximation instead")

        # Fallback: circular approximation
        theta = np.linspace(0, 2*np.pi, 100)
        return np.column_stack([0.3*np.cos(theta), 0.2*np.sin(theta)])

    bunny_points = load_bunny_contour()

    # Define computational domain - 2D domain [-1.5, 1.5]² with bunny cutout
    interior = CartesianDomain({"x": [-1.5, 1.5], "y": [-1.5, 1.5]})
    inlet = CartesianDomain({"x": -1.5, "y": [-1.5, 1.5]})      # Left boundary
    outlet = CartesianDomain({"x": 1.5, "y": [-1.5, 1.5]})     # Right boundary
    wall_top = CartesianDomain({"x": [-1.5, 1.5], "y": 1.5})   # Top wall
    wall_bottom = CartesianDomain({"x": [-1.5, 1.5], "y": -1.5}) # Bottom wall

    # Spatial domain
    spatial_domain = interior

    # Define domains dictionary
    domains = {
        "interior": interior,
        "inlet": inlet,
        "outlet": outlet,
        "wall_top": wall_top,
        "wall_bottom": wall_bottom,
        "bunny_surface": interior  # Will be handled separately
    }

    @staticmethod
    def momentum_x_equation(input_, output_):
        """
        X-momentum equation: u∂u/∂x + v∂u/∂y = -∂p/∂x + ν∇²u
        Steady-state version (no time derivatives)
        """
        u = output_.extract("u")
        v = output_.extract("v")
        p = output_.extract("p")

        # Compute gradients
        u_grad = grad(u, input_, components=["u"], d=["x", "y"])
        p_grad = grad(p, input_, components=["p"], d=["x"])

        # Compute Laplacian
        u_laplacian = laplacian(u, input_, components=["u"], d=["x", "y"])

        # Advection terms: u∂u/∂x + v∂u/∂y
        u_x = u_grad.extract("dudx")
        u_y = u_grad.extract("dudy")
        advection_term = u * u_x + v * u_y

        # Pressure gradient term
        p_x = p_grad.extract("dpdx")

        # Viscous term
        viscous_term = NavierStokesBunnySteadyProblem.nu * u_laplacian.extract("ddu")

        # Residual: advection + pressure_grad - viscous = 0
        return advection_term + p_x - viscous_term

    @staticmethod
    def momentum_y_equation(input_, output_):
        """
        Y-momentum equation: u∂v/∂x + v∂v/∂y = -∂p/∂y + ν∇²v
        Steady-state version (no time derivatives)
        """
        u = output_.extract("u")
        v = output_.extract("v")
        p = output_.extract("p")

        # Compute gradients
        v_grad = grad(v, input_, components=["v"], d=["x", "y"])
        p_grad = grad(p, input_, components=["p"], d=["y"])

        # Compute Laplacian
        v_laplacian = laplacian(v, input_, components=["v"], d=["x", "y"])

        # Advection terms: u∂v/∂x + v∂v/∂y
        v_x = v_grad.extract("dvdx")
        v_y = v_grad.extract("dvdy")
        advection_term = u * v_x + v * v_y

        # Pressure gradient term
        p_y = p_grad.extract("dpdy")

        # Viscous term
        viscous_term = NavierStokesBunnySteadyProblem.nu * v_laplacian.extract("ddv")

        # Residual: advection + pressure_grad - viscous = 0
        return advection_term + p_y - viscous_term

    @staticmethod
    def continuity_equation(input_, output_):
        """
        Continuity equation: ∂u/∂x + ∂v/∂y = 0
        """
        # Compute velocity divergence
        velocity_div = div(
            output_, input_,
            components=["u", "v"],
            d=["x", "y"]
        )
        return velocity_div

    @staticmethod
    def inlet_velocity_u(input_, output_):
        """
        Inlet boundary condition: uniform velocity profile
        u(-1.5, y) = u_inlet
        """
        u = output_.extract("u")
        u_inlet_value = NavierStokesBunnySteadyProblem.u_inlet

        return u - u_inlet_value

    @staticmethod
    def bunny_no_slip_u(input_, output_):
        """
        No-slip condition on bunny surface: u = 0
        """
        u = output_.extract("u")
        return u

    @staticmethod
    def bunny_no_slip_v(input_, output_):
        """
        No-slip condition on bunny surface: v = 0
        """
        v = output_.extract("v")
        return v

    @staticmethod
    def outlet_pressure_gradient(input_, output_):
        """
        Outlet boundary condition: zero pressure gradient ∂p/∂x = 0
        """
        p = output_.extract("p")
        p_grad = grad(p, input_, components=["p"], d=["x"])
        return p_grad.extract("dpdx")

    # Define conditions as class attribute
    conditions = {
        # Navier-Stokes equations in interior
        "ns_momentum_x": Condition(
            domain="interior",
            equation=Equation(momentum_x_equation)
        ),
        "ns_momentum_y": Condition(
            domain="interior",
            equation=Equation(momentum_y_equation)
        ),
        "ns_continuity": Condition(
            domain="interior",
            equation=Equation(continuity_equation)
        ),

        # Boundary conditions
        "inlet_u": Condition(
            domain="inlet",
            equation=Equation(inlet_velocity_u)
        ),
        "inlet_v": Condition(
            domain="inlet",
            equation=FixedValue(0.0, components=["v"])
        ),
        "wall_top_u": Condition(
            domain="wall_top",
            equation=FixedValue(0.0, components=["u"])
        ),
        "wall_top_v": Condition(
            domain="wall_top",
            equation=FixedValue(0.0, components=["v"])
        ),
        "wall_bottom_u": Condition(
            domain="wall_bottom",
            equation=FixedValue(0.0, components=["u"])
        ),
        "wall_bottom_v": Condition(
            domain="wall_bottom",
            equation=FixedValue(0.0, components=["v"])
        ),
        "outlet_p_grad": Condition(
            domain="outlet",
            equation=Equation(outlet_pressure_gradient)
        ),
        # Bunny surface conditions will be added dynamically
        "bunny_u": Condition(
            domain="bunny_surface",
            equation=Equation(bunny_no_slip_u)
        ),
        "bunny_v": Condition(
            domain="bunny_surface",
            equation=Equation(bunny_no_slip_v)
        )
    }


def is_inside_bunny(points, bunny_contour):
    """
    Check if points are inside the bunny contour
    """
    try:
        poly = Polygon(bunny_contour)
        inside = np.array([poly.contains(Point(p)) for p in points])
        return inside
    except:
        # Fallback: use distance-based approach
        distances = cdist(points, bunny_contour).min(axis=1)
        return distances < 0.1


def sample_domain_excluding_bunny(domain_bounds, bunny_contour, n_points):
    """
    Sample points in domain excluding bunny interior
    """
    x_min, x_max = domain_bounds['x']
    y_min, y_max = domain_bounds['y']

    # Generate more points than needed
    n_candidate = int(n_points * 2)
    x_rand = np.random.uniform(x_min, x_max, n_candidate)
    y_rand = np.random.uniform(y_min, y_max, n_candidate)

    points = np.column_stack([x_rand, y_rand])

    # Filter out points inside bunny
    outside_bunny = ~is_inside_bunny(points, bunny_contour)
    valid_points = points[outside_bunny]

    # If we don't have enough points, generate more
    while len(valid_points) < n_points:
        additional_points = np.column_stack([
            np.random.uniform(x_min, x_max, n_candidate),
            np.random.uniform(y_min, y_max, n_candidate)
        ])
        outside = ~is_inside_bunny(additional_points, bunny_contour)
        valid_points = np.vstack([valid_points, additional_points[outside]])

    return valid_points[:n_points]


def sample_bunny_surface(bunny_contour, n_points):
    """
    Sample points on bunny surface
    """
    # Interpolate along bunny contour
    n_contour = len(bunny_contour)
    indices = np.linspace(0, n_contour-1, n_points).astype(int)
    surface_points = bunny_contour[indices]

    return surface_points


def compute_mean_pressure_on_bunny(solver, bunny_contour):
    """
    Compute mean pressure on front-facing bunny contour (x < 0)
    Steady-state version (no time dimension)

    Parameters:
    -----------
    solver : PINN
        Trained PINN solver
    bunny_contour : np.ndarray
        Bunny contour points

    Returns:
    --------
    float
        Mean pressure on front-facing surface
    """
    # Select front-facing points (x < 0)
    front_mask = bunny_contour[:, 0] < 0
    front_points = bunny_contour[front_mask]

    if len(front_points) == 0:
        return 0.0

    # Create test points (only x, y for steady state)
    test_tensor = LabelTensor(torch.tensor(front_points, dtype=torch.float32), ["x", "y"])

    with torch.no_grad():
        solution = solver(test_tensor)
        pressure = solution.extract("p").numpy()

    return np.mean(pressure)


def solve_navier_stokes_bunny_steady(
    nu=0.01,
    u_inlet=1.0,
    n_interior=8000,
    n_boundary=1000,
    n_bunny_surface=1500,
    max_epochs=5000,
    learning_rate=1e-3,
    layers=[256, 256, 256, 256, 256],
    plot_results=True
):
    """
    Solve 2D steady-state Navier-Stokes equations around Stanford Bunny using PINN

    Parameters:
    -----------
    nu : float
        Kinematic viscosity
    u_inlet : float
        Inlet velocity
    n_interior : int
        Number of interior collocation points
    n_boundary : int
        Number of boundary points per boundary
    n_bunny_surface : int
        Number of points on bunny surface
    max_epochs : int
        Maximum training epochs
    learning_rate : float
        Learning rate for optimization
    layers : list
        Neural network architecture
    plot_results : bool
        Whether to plot results

    Returns:
    --------
    solver : PINN
        Trained PINN solver
    trainer : Trainer
        PINA trainer object
    problem : NavierStokesBunnySteadyProblem
        Problem instance
    """

    print("=== Steady-State Navier-Stokes Bunny PINN Solver ===")
    print(f"Kinematic viscosity (ν): {nu}")
    print(f"Inlet velocity: {u_inlet}")
    print(f"Reynolds number (Re): {u_inlet*1.0/nu:.1f}")  # Based on characteristic length = 1

    # Set parameters in problem class
    NavierStokesBunnySteadyProblem.nu = nu
    NavierStokesBunnySteadyProblem.u_inlet = u_inlet

    # Create problem instance
    problem = NavierStokesBunnySteadyProblem()

    # Get bunny contour
    bunny_contour = NavierStokesBunnySteadyProblem.bunny_points
    print(f"Bunny contour loaded with {len(bunny_contour)} points")

    # Custom discretization for all domains
    print("\nCustom discretization of all domains...")

    # Sample interior points excluding bunny
    interior_points = sample_domain_excluding_bunny(
        {'x': [-1.5, 1.5], 'y': [-1.5, 1.5]},
        bunny_contour, n_interior
    )
    interior_tensor = LabelTensor(torch.tensor(interior_points, dtype=torch.float32), ["x", "y"])

    # Sample bunny surface points
    bunny_surface_points = sample_bunny_surface(bunny_contour, n_bunny_surface)
    bunny_surface_tensor = LabelTensor(torch.tensor(bunny_surface_points, dtype=torch.float32), ["x", "y"])

    # Sample boundary points
    # Inlet boundary
    inlet_y = np.random.uniform(-1.5, 1.5, n_boundary)
    inlet_points = np.column_stack([np.full(n_boundary, -1.5), inlet_y])
    inlet_tensor = LabelTensor(torch.tensor(inlet_points, dtype=torch.float32), ["x", "y"])

    # Outlet boundary
    outlet_y = np.random.uniform(-1.5, 1.5, n_boundary)
    outlet_points = np.column_stack([np.full(n_boundary, 1.5), outlet_y])
    outlet_tensor = LabelTensor(torch.tensor(outlet_points, dtype=torch.float32), ["x", "y"])

    # Top wall
    top_x = np.random.uniform(-1.5, 1.5, n_boundary)
    top_points = np.column_stack([top_x, np.full(n_boundary, 1.5)])
    top_tensor = LabelTensor(torch.tensor(top_points, dtype=torch.float32), ["x", "y"])

    # Bottom wall
    bottom_x = np.random.uniform(-1.5, 1.5, n_boundary)
    bottom_points = np.column_stack([bottom_x, np.full(n_boundary, -1.5)])
    bottom_tensor = LabelTensor(torch.tensor(bottom_points, dtype=torch.float32), ["x", "y"])

    # Manually set discretised domains
    problem._discretised_domains = {
        "interior": interior_tensor,
        "bunny_surface": bunny_surface_tensor,
        "inlet": inlet_tensor,
        "outlet": outlet_tensor,
        "wall_top": top_tensor,
        "wall_bottom": bottom_tensor
    }

    print(f"Interior points: {len(interior_points)}")
    print(f"Bunny surface points: {len(bunny_surface_points)}")
    print(f"Boundary points: {n_boundary * 4}")

    # Create neural network model
    model = FeedForward(
        layers=layers,
        func=torch.nn.Tanh,
        output_dimensions=len(problem.output_variables),
        input_dimensions=len(problem.input_variables)  # Should be 2 for (x,y)
    )

    print(f"\nNeural Network Architecture:")
    print(f"Input dimensions: 2 (x, y)")
    print(f"Output dimensions: {len(problem.output_variables)} (u, v, p)")
    print(f"Hidden layers: {layers}")
    print(f"Activation: Tanh")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    # Create PINN solver
    solver = PINN(
        problem=problem,
        model=model
    )

    # Create trainer with callbacks
    trainer = Trainer(
        solver=solver,
        max_epochs=max_epochs,
        accelerator="cpu",  # Change to "gpu" if available
        callbacks=[MetricTracker()],
        enable_model_summary=False,
        enable_progress_bar=True
    )

    print(f"\nStarting training for {max_epochs} epochs...")
    print(f"Learning rate: {learning_rate}")

    # Train the model
    trainer.train()

    print("\nTraining completed!")

    # Plot results if requested
    if plot_results:
        plot_solution_bunny_steady(solver, problem, bunny_contour)
        plot_training_history(trainer)

    return solver, trainer, problem


def plot_solution_bunny_steady(solver, problem, bunny_contour, n_points=150):
    """Plot the trained steady-state PINN solution around bunny"""

    print("\nGenerating solution plots...")

    # Create test points for visualization
    x = torch.linspace(-1.5, 1.5, n_points)
    y = torch.linspace(-1.5, 1.5, n_points)
    X, Y = torch.meshgrid(x, y, indexing='ij')

    # Flatten and create LabelTensor
    x_flat = X.flatten().unsqueeze(1)
    y_flat = Y.flatten().unsqueeze(1)
    test_points = LabelTensor(torch.cat([x_flat, y_flat], dim=1), ["x", "y"])

    # Get solution from trained model
    with torch.no_grad():
        solution = solver(test_points)
        u = solution.extract("u").reshape(X.shape)
        v = solution.extract("v").reshape(X.shape)
        p = solution.extract("p").reshape(X.shape)

    # Mask points inside bunny
    X_np = X.numpy()
    Y_np = Y.numpy()

    # Create mask for bunny interior
    grid_points = np.column_stack([X_np.flatten(), Y_np.flatten()])
    inside_bunny = is_inside_bunny(grid_points, bunny_contour)
    inside_bunny_2d = inside_bunny.reshape(X.shape)

    # Mask the solution
    u_np = u.numpy()
    v_np = v.numpy()
    p_np = p.numpy()

    u_np[inside_bunny_2d] = np.nan
    v_np[inside_bunny_2d] = np.nan
    p_np[inside_bunny_2d] = np.nan

    # Compute velocity magnitude
    vel_mag_np = np.sqrt(u_np**2 + v_np**2)

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Steady-State Navier-Stokes Flow around Stanford Bunny', fontsize=16)

    # Plot u-velocity
    u_min, u_max = np.nanmin(u_np), np.nanmax(u_np)
    if u_max - u_min < 1e-10:
        u_levels = np.linspace(u_min - 1e-6, u_max + 1e-6, 20)
    else:
        u_levels = np.linspace(u_min, u_max, 50)
    im1 = axes[0,0].contourf(X_np, Y_np, u_np, levels=u_levels, cmap='RdYlBu', extend='both')
    axes[0,0].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,0].set_title('u-velocity')
    axes[0,0].set_xlabel('x')
    axes[0,0].set_ylabel('y')
    axes[0,0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0,0])

    # Plot v-velocity
    v_min, v_max = np.nanmin(v_np), np.nanmax(v_np)
    if v_max - v_min < 1e-10:
        v_levels = np.linspace(v_min - 1e-6, v_max + 1e-6, 20)
    else:
        v_levels = np.linspace(v_min, v_max, 50)
    im2 = axes[0,1].contourf(X_np, Y_np, v_np, levels=v_levels, cmap='RdYlBu', extend='both')
    axes[0,1].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,1].set_title('v-velocity')
    axes[0,1].set_xlabel('x')
    axes[0,1].set_ylabel('y')
    axes[0,1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[0,1])

    # Plot pressure
    p_min, p_max = np.nanmin(p_np), np.nanmax(p_np)
    if p_max - p_min < 1e-10:
        p_levels = np.linspace(p_min - 1e-6, p_max + 1e-6, 20)
    else:
        p_levels = np.linspace(p_min, p_max, 50)
    im3 = axes[0,2].contourf(X_np, Y_np, p_np, levels=p_levels, cmap='RdYlBu', extend='both')
    axes[0,2].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[0,2].set_title('Pressure')
    axes[0,2].set_xlabel('x')
    axes[0,2].set_ylabel('y')
    axes[0,2].set_aspect('equal')
    plt.colorbar(im3, ax=axes[0,2])

    # Plot velocity magnitude
    mag_min, mag_max = np.nanmin(vel_mag_np), np.nanmax(vel_mag_np)
    if mag_max - mag_min < 1e-10:
        mag_levels = np.linspace(mag_min - 1e-6, mag_max + 1e-6, 20)
    else:
        mag_levels = np.linspace(mag_min, mag_max, 50)
    im4 = axes[1,0].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', extend='both')
    axes[1,0].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=2, label='Bunny')
    axes[1,0].set_title('Velocity Magnitude')
    axes[1,0].set_xlabel('x')
    axes[1,0].set_ylabel('y')
    axes[1,0].set_aspect('equal')
    plt.colorbar(im4, ax=axes[1,0])

    # Plot streamlines
    try:
        # Create a mask for streamplot to avoid bunny interior
        u_stream = np.copy(u_np)
        v_stream = np.copy(v_np)
        u_stream[inside_bunny_2d] = 0
        v_stream[inside_bunny_2d] = 0

        axes[1,1].streamplot(X_np, Y_np, u_stream, v_stream, density=1, color='black', arrowsize=1.0)
        axes[1,1].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', alpha=0.6, extend='both')
    except ValueError:
        # Fallback to quiver plot if streamplot fails
        skip = 4
        axes[1,1].quiver(X_np[::skip,::skip], Y_np[::skip,::skip],
                        u_np[::skip,::skip], v_np[::skip,::skip],
                        scale=20, alpha=0.7)
        axes[1,1].contourf(X_np, Y_np, vel_mag_np, levels=mag_levels, cmap='viridis', alpha=0.6, extend='both')

    axes[1,1].plot(bunny_contour[:, 0], bunny_contour[:, 1], 'k-', linewidth=3, label='Bunny')
    axes[1,1].set_title('Flow Field')
    axes[1,1].set_xlabel('x')
    axes[1,1].set_ylabel('y')
    axes[1,1].set_aspect('equal')

    # Plot pressure along bunny contour
    front_mask = bunny_contour[:, 0] < 0
    front_contour = bunny_contour[front_mask]

    if len(front_contour) > 0:
        surface_tensor = LabelTensor(torch.tensor(front_contour, dtype=torch.float32), ["x", "y"])

        with torch.no_grad():
            surface_solution = solver(surface_tensor)
            surface_pressure = surface_solution.extract("p").numpy()

        # Calculate displacement along contour for plotting
        angles = np.arctan2(front_contour[:, 1], front_contour[:, 0])
        sorted_indices = np.argsort(angles)
        sorted_contour = front_contour[sorted_indices]

        # Compute cumulative displacement along contour
        displacements = np.zeros(len(sorted_contour))
        for i in range(1, len(sorted_contour)):
            displacements[i] = displacements[i-1] + np.linalg.norm(sorted_contour[i] - sorted_contour[i-1])

        axes[1,2].plot(displacements, surface_pressure[sorted_indices], 'bo-', linewidth=2)
        axes[1,2].set_xlabel('Displacement along contour')
        axes[1,2].set_ylabel('Pressure')
        axes[1,2].set_title('Pressure on Bunny Front Surface')
        axes[1,2].grid(True)

        mean_p = np.mean(surface_pressure)
        axes[1,2].axhline(y=mean_p, color='red', linestyle='--',
                         label=f'Mean P = {mean_p:.4f}')
        axes[1,2].legend()
    else:
        axes[1,2].text(0.5, 0.5, 'No front surface found',
                      transform=axes[1,2].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig('bunny_flow_steady_solution.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Solution saved as 'bunny_flow_steady_solution.png'")


def plot_training_history(trainer):
    """Plot training loss history"""

    if len(trainer.callbacks) > 0 and hasattr(trainer.callbacks[0], 'metrics'):
        metrics = trainer.callbacks[0].metrics

        plt.figure(figsize=(10, 6))

        # Total Loss
        epochs = range(1, len(metrics['train_loss']) + 1)
        plt.semilogy(epochs, metrics['train_loss'], 'b-', label='Total Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss History')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('training_history_steady.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Training history saved as 'training_history_steady.png'")
    else:
        print("No training metrics available for plotting")


def inverse_problem_solver(target_mean_pressure, initial_u_inlet=1.0, tolerance=1e-3, max_iterations=10):
    """
    Solve inverse problem to find inlet velocity for target mean pressure in steady state

    Parameters:
    -----------
    target_mean_pressure : float
        Target mean pressure on bunny front surface
    initial_u_inlet : float
        Initial guess for inlet velocity
    tolerance : float
        Convergence tolerance
    max_iterations : int
        Maximum number of optimization iterations

    Returns:
    --------
    float
        Optimal inlet velocity
    """
    print(f"\n=== Inverse Problem Solver (Steady State) ===")
    print(f"Target mean pressure: {target_mean_pressure:.6f}")

    def objective_function(u_inlet_val):
        """Objective function for optimization"""
        print(f"\nTrying inlet velocity: {u_inlet_val[0]:.4f}")

        # Solve forward problem
        solver, trainer, problem = solve_navier_stokes_bunny_steady(
            u_inlet=u_inlet_val[0],
            max_epochs=1000,  # Reduced for faster iteration
            plot_results=False
        )

        # Compute mean pressure
        mean_p = compute_mean_pressure_on_bunny(
            solver, NavierStokesBunnySteadyProblem.bunny_points
        )

        error = (mean_p - target_mean_pressure)**2
        print(f"Computed mean pressure: {mean_p:.6f}, Error: {error:.8f}")

        return error

    # Use scipy optimization
    result = minimize(
        objective_function,
        [initial_u_inlet],
        method='Nelder-Mead',
        options={'xatol': tolerance, 'maxiter': max_iterations}
    )

    optimal_u_inlet = result.x[0]
    print(f"\nOptimal inlet velocity found: {optimal_u_inlet:.6f}")
    print(f"Final error: {result.fun:.8f}")

    return optimal_u_inlet


def main():
    """Main function to run steady-state Stanford Bunny Navier-Stokes PINN solver"""

    print("=== Steady-State Stanford Bunny Flow Simulation ===")
    print("1. Forward Problem - Simulate flow with given inlet velocity")
    print("2. Inverse Problem - Find inlet velocity for target pressure")
    print("3. Full Analysis - Both forward and inverse problems")

    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--auto':
        choice = "3"
        print(f"\nAuto-selected: Full Analysis")
    else:
        choice = input("\nEnter choice (1-3) or press Enter for default [3]: ").strip()
        if choice == "":
            choice = "3"

    # Problem parameters
    nu = 0.01  # Kinematic viscosity
    u_inlet_initial = 1.0  # Initial inlet velocity

    if choice == "1" or choice == "3":
        print(f"\n=== Forward Problem (Steady State) ===")
        # Solve the forward problem
        solver, trainer, problem = solve_navier_stokes_bunny_steady(
            nu=nu,
            u_inlet=u_inlet_initial,
            n_interior=5000,
            n_boundary=1000,
            n_bunny_surface=1200,
            max_epochs=400,
            learning_rate=1e-3,
            layers=[256, 256, 256, 256],
            plot_results=True
        )

        # Compute mean pressure for inverse problem target
        bunny_contour = NavierStokesBunnySteadyProblem.bunny_points
        mean_pressure_original = compute_mean_pressure_on_bunny(solver, bunny_contour)
        target_pressure = 0.5 * mean_pressure_original  # 50% of original

        print(f"\nForward problem complete!")
        print(f"Mean pressure with u_inlet={u_inlet_initial}: {mean_pressure_original:.6f}")
        print(f"Target pressure (50% of original): {target_pressure:.6f}")

        if choice == "1":
            return solver, trainer, mean_pressure_original

    if choice == "2" or choice == "3":
        if choice == "2":
            # User needs to specify target pressure
            target_pressure = float(input("Enter target mean pressure: "))

        print(f"\n=== Inverse Problem (Steady State) ===")
        optimal_u_inlet = inverse_problem_solver(
            target_mean_pressure=target_pressure,
            initial_u_inlet=u_inlet_initial
        )

        # Solve with optimal inlet velocity for verification
        print(f"\n=== Verification with Optimal Inlet Velocity ===")
        solver_opt, trainer_opt, problem_opt = solve_navier_stokes_bunny_steady(
            nu=nu,
            u_inlet=optimal_u_inlet,
            n_interior=5000,
            n_boundary=1000,
            n_bunny_surface=1200,
            max_epochs=2000,  # More epochs for final verification
            plot_results=True
        )

        final_mean_pressure = compute_mean_pressure_on_bunny(
            solver_opt, bunny_contour
        )

        print(f"\nInverse problem verification:")
        print(f"Optimal inlet velocity: {optimal_u_inlet:.6f}")
        print(f"Target pressure: {target_pressure:.6f}")
        print(f"Achieved pressure: {final_mean_pressure:.6f}")
        print(f"Error: {abs(final_mean_pressure - target_pressure):.6f}")

        return solver_opt, trainer_opt, optimal_u_inlet, final_mean_pressure

    print(f"\nAnalysis complete!")

    if choice == "1":
        return solver, trainer, mean_pressure_original
    else:
        return solver, trainer


if __name__ == "__main__":
    # Run the main function
    solver, trainer, problem = main()
